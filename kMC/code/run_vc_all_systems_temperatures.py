"""Temperature sweeps for the four reference carbon-vacancy KMC systems.

Keep this file beside run_vme_all_systems_temperatures.py, fast_kmc.py, the
VC model/scaler/parameter files, and POSCAR_101010_ZrC. The 45-component VC
feature definition is implemented here so it cannot be confused with VMe features.
"""

import argparse
import itertools
import json
import os
import random
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from ase.io import read
from scipy.spatial import cKDTree

from run_vme_all_systems_temperatures import (
    SEED_SYSTEM_ORDER,
    all_systems,
    composition_text,
    load_fast_module,
    selected_systems,
)

TEMPERATURES = (3600, 3200, 2800, 2400, 2000)
SPECIES = ("Ti", "Zr", "Hf", "Nb", "Ta")


def shell(tree, site, cutoff):
    outer = set(tree.query_ball_point(site, cutoff + 0.1))
    inner = set(tree.query_ball_point(site, cutoff - 0.1))
    return list(outer - inner)


def feature_counts(atoms, tree, site, radii, box):
    site = np.mod(site, box)
    result = np.zeros(len(SPECIES) * len(radii), dtype=float)
    symbols = np.asarray(atoms.get_chemical_symbols())
    for shell_index, radius in enumerate(radii):
        neighbors = shell(tree, site, radius)
        neighbor_symbols = symbols[neighbors]
        start = shell_index * len(SPECIES)
        result[start : start + len(SPECIES)] = [
            np.count_nonzero(neighbor_symbols == element) for element in SPECIES
        ]
    return result


def periodic_midpoint(site1, site2, box):
    delta = np.asarray(site2) - np.asarray(site1)
    delta -= np.round(delta / box) * box
    return np.mod(np.asarray(site1) + 0.5 * delta, box)


def vc_features(atoms, tree, vacancy, destination, box, legacy_midpoint=False):
    if legacy_midpoint:
        midpoint = 0.5 * (np.asarray(vacancy) + np.asarray(destination))
    else:
        midpoint = periodic_midpoint(vacancy, destination, box)
    return np.concatenate(
        [
            feature_counts(atoms, tree, vacancy, (2.25, 3.8, 5.03), box),
            feature_counts(atoms, tree, destination, (2.25, 3.8, 5.03), box),
            feature_counts(atoms, tree, midpoint, (1.6, 2.75, 3.56), box),
        ]
    )


def make_structure(workdir, poscar, system, structure_seed):
    fast = load_fast_module(workdir)
    atoms = read(poscar, format="vasp")
    composition = fast.parse_composition(composition_text(system))
    atoms = fast.apply_composition(atoms, composition, structure_seed)
    random.seed(structure_seed)
    carbon = [i for i, atom in enumerate(atoms) if atom.symbol == "C"]
    removed = random.choice(carbon)
    vacancy = atoms.positions[removed].copy()
    atoms = atoms[[i for i in range(len(atoms)) if i != removed]]
    box = atoms.cell.lengths()
    atoms.set_positions(np.mod(atoms.positions, box))
    return atoms, vacancy, box


def simulate(task):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    workdir = Path(task["workdir"])
    fast = load_fast_module(workdir)
    structure_seed = task["base_seed"] + task["system_index"] * 10000
    event_seed = structure_seed + int(task["temperature"])
    atoms, vacancy, box = make_structure(workdir, Path(task["poscar"]), task["system"], structure_seed)
    random.seed(event_seed)
    np.random.seed(event_seed)
    model = fast.load_model(workdir / "final_VC_model.pth", workdir / "best_params_VC.pkl", 45)
    scaler = joblib.load(workdir / "scaler_VC.pkl")
    carbon_indices = np.array([atom.index for atom in atoms if atom.symbol == "C"], dtype=int)
    is_carbon = np.zeros(len(atoms), dtype=bool)
    is_carbon[carbon_indices] = True
    displacements = np.zeros((len(atoms), 3), dtype=float)
    beta = 1.0 / (8.617333262145e-5 * task["temperature"])
    attempt_frequency = 3.926e13
    total_time = 0.0
    energy_sum = 0.0
    energy_min = np.inf
    energy_max = -np.inf
    started = time.time()
    for step in range(task["steps"]):
        positions = np.mod(atoms.positions, box)
        atoms.set_positions(positions)
        tree = cKDTree(positions, boxsize=box)
        neighbors = [i for i in shell(tree, np.mod(vacancy, box), 3.18) if is_carbon[i]]
        if not neighbors:
            raise RuntimeError("No carbon jump sites found")
        sites = positions[neighbors]
        features = np.asarray(
            [
                vc_features(
                    atoms,
                    tree,
                    vacancy,
                    site,
                    box,
                    legacy_midpoint=task["legacy_midpoint"],
                )
                for site in sites
            ]
        )
        x = torch.tensor(scaler.transform(features), dtype=torch.float32)
        with torch.no_grad():
            energies = model(x).numpy().reshape(-1)
        rates = np.asarray(attempt_frequency * np.exp(-beta * energies), dtype=np.float64)
        total_rate = float(np.sum(rates, dtype=np.float64))
        if not np.isfinite(total_rate) or total_rate <= 0.0 or not np.all(np.isfinite(rates)):
            raise FloatingPointError(
                f"Invalid jump rates at step={step + 1}, system={task['system']}, "
                f"temperature={task['temperature']}, energy_min={float(np.min(energies))}, "
                f"energy_max={float(np.max(energies))}, total_rate={total_rate}"
            )
        cumulative_rates = np.cumsum(rates, dtype=np.float64)
        cumulative_rates[-1] = total_rate
        threshold = np.random.rand() * total_rate
        event = int(np.searchsorted(cumulative_rates, threshold, side="right"))
        # Defensive guard against a last-bit floating-point roundoff.
        event = min(event, len(neighbors) - 1)
        selected_index = neighbors[event]
        selected_site = sites[event].copy()
        total_time += np.log(1.0 / np.random.rand()) / total_rate
        chosen_energy = float(energies[event])
        energy_sum += chosen_energy
        energy_min = min(energy_min, chosen_energy)
        energy_max = max(energy_max, chosen_energy)
        jump = np.asarray(vacancy) - selected_site
        jump -= np.round(jump / box) * box
        displacements[selected_index] += jump
        atoms.positions[selected_index] = np.mod(vacancy, box)
        vacancy = selected_site
    msd = float(np.sum(displacements[carbon_indices] ** 2) / task["atom_num"])
    correlation = task["atom_num"] * msd / (task["steps"] * (2.25**2 * 2.0))
    jump_frequency = task["steps"] / (task["atom_num"] * total_time)
    diffusion = msd / (6.0 * total_time) * 1e-20
    return {
        "status": "ok",
        "system": task["system"],
        "temperature_K": task["temperature"],
        "structure_seed": structure_seed,
        "event_seed": event_seed,
        "diffusion_coefficient": diffusion,
        "correlation_factor": correlation,
        "jump_frequency": jump_frequency,
        "total_time": total_time,
        "final_msd": msd,
        "steps": task["steps"],
        "selected_energy_mean_eV": energy_sum / task["steps"],
        "selected_energy_min_eV": energy_min,
        "selected_energy_max_eV": energy_max,
        "run_time_seconds": time.time() - started,
        "midpoint_mode": "legacy" if task["legacy_midpoint"] else "periodic",
    }


def row_key(row):
    return f'{row["system"]}|{int(row["temperature_K"])}'


def save_checkpoint(path, rows):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def failure_row(task, error):
    return {
        "status": "error",
        "system": task["system"],
        "temperature_K": task["temperature"],
        "error": f"{type(error).__name__}: {error}",
        "traceback": traceback.format_exc(),
    }


def write_excel(path, rows, systems, temperatures):
    good = [r for r in rows if r.get("status") == "ok" and r["system"] in systems
            and r["temperature_K"] in temperatures]
    if not good:
        return
    order = {v: i for i, v in enumerate(temperatures)}
    good.sort(key=lambda r: (systems.index(r["system"]), order[int(r["temperature_K"])]))
    summary = pd.DataFrame(
        [
            {
                "System": r["system"],
                "Folder": int(r["temperature_K"]),
                "Diffusion Coefficient for Carbon": r["diffusion_coefficient"],
                "Correlation Factor for Carbon": r["correlation_factor"],
                "Total time": r["total_time"],
                "Jump Frequency for Carbon": r["jump_frequency"],
                "Steps": r["steps"],
                "Structure seed": r["structure_seed"],
                "Event seed": r["event_seed"],
                "Midpoint mode": r["midpoint_mode"],
            }
            for r in good
        ]
    )
    temp = path.with_name(path.stem + ".tmp.xlsx")
    with pd.ExcelWriter(temp, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        for system in systems:
            frame = summary[summary["System"] == system].drop(
                columns=["System", "Steps", "Structure seed", "Event seed", "Midpoint mode"]
            )
            frame.to_excel(writer, sheet_name=system, index=False)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--poscar", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("all_vc_temperatures.xlsx"))
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--temperatures", default=",".join(map(str, TEMPERATURES)))
    parser.add_argument("--systems", default="")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--base-seed", type=int, default=20261117)
    parser.add_argument("--atom-num", type=int, default=4000)
    parser.add_argument(
        "--legacy-midpoint",
        action="store_true",
        help="Reproduce the old non-periodic transition midpoint; default is corrected PBC.",
    )
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    args.workdir = args.workdir.resolve()
    args.poscar = (args.poscar or (args.workdir / "POSCAR_101010_ZrC")).resolve()
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temperatures = [int(x) for x in args.temperatures.split(",") if x.strip()]
    systems = selected_systems(args.systems)
    checkpoint = args.output.with_suffix(".checkpoint.json")
    rows = [] if args.fresh or not checkpoint.exists() else json.loads(checkpoint.read_text(encoding="utf-8"))
    midpoint_mode = "legacy" if args.legacy_midpoint else "periodic"
    matching = [r for r in rows if r.get("status") == "ok"
                and r["system"] in systems and r["temperature_K"] in temperatures]
    if any(r["steps"] != args.steps or r["midpoint_mode"] != midpoint_mode for r in matching):
        parser.error("Checkpoint settings differ from this run. Choose a new --output.")
    completed = {row_key(r) for r in matching}
    system_order = all_systems(SEED_SYSTEM_ORDER)
    tasks = []
    for system in systems:
        for temperature in temperatures:
            if f"{system}|{temperature}" in completed:
                continue
            tasks.append(
                {
                    "workdir": str(args.workdir),
                    "poscar": str(args.poscar),
                    "system": system,
                    "system_index": system_order.index(system),
                    "temperature": temperature,
                    "steps": args.steps,
                    "base_seed": args.base_seed,
                    "atom_num": args.atom_num,
                    "legacy_midpoint": args.legacy_midpoint,
                }
            )
    print(f"Pending runs: {len(tasks)}; output: {args.output}", flush=True)
    failures = []
    if args.workers == 1:
        for task in tasks:
            try:
                rows.append(simulate(task))
            except Exception as error:
                failed = failure_row(task, error)
                rows.append(failed)
                failures.append(failed)
                save_checkpoint(checkpoint, rows)
                print(
                    f'FAILED {task["system"]} {task["temperature"]} K: {failed["error"]}',
                    flush=True,
                )
                continue
            save_checkpoint(checkpoint, rows)
            write_excel(args.output, rows, systems, temperatures)
            print(f'completed {task["system"]} {task["temperature"]} K', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(simulate, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    rows.append(future.result())
                except Exception as error:
                    failed = failure_row(task, error)
                    rows.append(failed)
                    failures.append(failed)
                    save_checkpoint(checkpoint, rows)
                    print(
                        f'FAILED {task["system"]} {task["temperature"]} K: {failed["error"]}',
                        flush=True,
                    )
                    continue
                save_checkpoint(checkpoint, rows)
                write_excel(args.output, rows, systems, temperatures)
                print(f'completed {task["system"]} {task["temperature"]} K', flush=True)
    write_excel(args.output, rows, systems, temperatures)
    if failures:
        print(f"Finished with {len(failures)} failed runs; rerun the same command to retry them.")
        raise SystemExit(1)
    print(f"Finished: {args.output}")


if __name__ == "__main__":
    main()
