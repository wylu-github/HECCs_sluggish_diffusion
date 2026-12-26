"""Temperature sweeps for the four reference metal-vacancy KMC systems.

Put this script beside fast_kmc.py, the VZr/VZr_VC model files, scalers,
migration_energy_nn.py, get_feature_ase.py, and POSCAR_101010_ZrC.
The default production calculation is 4 systems x 5 temperatures x 100000 steps.
"""

import argparse
import importlib.util
import itertools
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ELEMENTS = ("Ti", "Zr", "Hf", "Nb", "Ta")
TEMPERATURES = (3600, 3200, 2800, 2400, 2000)
REFERENCE_SYSTEMS = ("TiZrHf", "TiZrHfNb", "TiZrHfNbTa", "HfNbTa")
SEED_SYSTEM_ORDER = (2, 3, 4, 5)


def all_systems(sizes=(2, 3)):
    return ["".join(x) for n in sizes for x in itertools.combinations(ELEMENTS, n)]


def selected_systems(text):
    if not text:
        return list(REFERENCE_SYSTEMS)
    requested = list(dict.fromkeys(x.strip() for x in text.split(",") if x.strip()))
    unknown = sorted(set(requested) - set(REFERENCE_SYSTEMS))
    if unknown:
        raise ValueError(f"Unknown systems: {unknown}; allowed: {REFERENCE_SYSTEMS}")
    if not requested:
        raise ValueError("Select at least one reference system")
    return requested


def composition_text(system):
    found = []
    rest = system
    for element in ELEMENTS:
        if element in rest:
            found.append(element)
            rest = rest.replace(element, "", 1)
    if rest or len(found) not in (2, 3, 4, 5):
        raise ValueError(f"Cannot parse system {system}")
    return ",".join(f"{element}=1" for element in found)


def load_fast_module(workdir):
    workdir = Path(workdir).resolve()
    sys.path.insert(0, str(workdir))
    spec = importlib.util.spec_from_file_location("fast_kmc_batch", workdir / "fast_kmc.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_task(task):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    workdir = Path(task["workdir"])
    fast = load_fast_module(workdir)
    structure_seed = task["base_seed"] + task["system_index"] * 10000
    event_seed = structure_seed + int(task["temperature"])
    composition = fast.parse_composition(composition_text(task["system"]))
    atoms, vacancy = fast.prepare_atoms(
        Path(task["poscar"]), composition, carbon_vacancies=task["carbon_vacancies"], seed=structure_seed
    )
    random.seed(event_seed)
    np.random.seed(event_seed)
    model_vzr = fast.load_model(workdir / "final_VZr_model.pth", workdir / "best_params_VZr.pkl", 50)
    model_vzr_vc = fast.load_model(
        workdir / "final_VZr_VC_model.pth", workdir / "best_params_VZr_VC.pkl", 65
    )
    import joblib

    scaler_vzr = joblib.load(workdir / "scaler_VZr.pkl")
    scaler_vzr_vc = joblib.load(workdir / "scaler_VZr_VC.pkl")
    result = fast.kmc_simulation_fast(
        atoms,
        boxsize=task["boxsize"],
        vac_site=vacancy,
        atom_num=task["atom_num"],
        model_vzr=model_vzr,
        model_vzr_vc=model_vzr_vc,
        scaler_vzr=scaler_vzr,
        scaler_vzr_vc=scaler_vzr_vc,
        num_steps=task["steps"],
        temperature=task["temperature"],
        msd_interval=task["msd_interval"],
        log_interval=0,
        trajectory_interval=0,
        output_dir=None,
    )
    result.pop("msd_records", None)
    return {
        "status": "ok",
        "system": task["system"],
        "temperature_K": task["temperature"],
        "structure_seed": structure_seed,
        "event_seed": event_seed,
        "carbon_vacancies": task["carbon_vacancies"],
        **result,
    }


def key(row):
    return f'{row["system"]}|{int(row["temperature_K"])}'


def save_checkpoint(path, rows):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def write_excel(path, rows, systems, temperatures):
    good = [r for r in rows if r.get("status") == "ok" and r["system"] in systems
            and r["temperature_K"] in temperatures]
    order = {v: i for i, v in enumerate(temperatures)}
    good.sort(key=lambda r: (systems.index(r["system"]), order[int(r["temperature_K"])]))
    summary = pd.DataFrame(
        [
            {
                "System": r["system"],
                "Folder": int(r["temperature_K"]),
                "Diffusion Coefficient for Metal": r["diffusion_coefficient"],
                "Correlation Factor for Metal": r["correlation_factor"],
                "Total time": r["total_time"],
                "Jump Frequency for Metal": r["jump_frequency"],
                "Steps": r["steps"],
                "Structure seed": r["structure_seed"],
                "Event seed": r["event_seed"],
            }
            for r in good
        ]
    )
    temp = path.with_name(path.stem + ".tmp.xlsx")
    with pd.ExcelWriter(temp, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        for system in systems:
            frame = summary[summary["System"] == system].drop(
                columns=["System", "Steps", "Structure seed", "Event seed"]
            )
            frame.to_excel(writer, sheet_name=system, index=False)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--poscar", type=Path, default=None)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--carbon-vacancies", type=int, default=0,
                        help="0 for V_Me; use 100 for the V_Me_C reference temperature series")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--temperatures", default=",".join(map(str, TEMPERATURES)))
    parser.add_argument("--systems", default="", help="Comma-separated subset, e.g. TiZr,HfNbTa")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--base-seed", type=int, default=20261117)
    parser.add_argument("--boxsize", type=float, default=45.0)
    parser.add_argument("--atom-num", type=int, default=4000)
    parser.add_argument("--msd-interval", type=int, default=1000)
    parser.add_argument("--fresh", action="store_true", help="Ignore an existing checkpoint")
    args = parser.parse_args()
    args.workdir = args.workdir.resolve()
    args.poscar = (args.poscar or (args.workdir / "POSCAR_101010_ZrC")).resolve()
    if args.carbon_vacancies < 0:
        parser.error("--carbon-vacancies must be non-negative")
    default_output = ("all_vme_temperatures.xlsx" if args.carbon_vacancies == 0
                      else f"all_vme_c{args.carbon_vacancies}_temperatures.xlsx")
    args.output = (args.output or Path(default_output)).resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temperatures = [int(x) for x in args.temperatures.split(",") if x.strip()]
    systems = selected_systems(args.systems)
    checkpoint = args.output.with_suffix(".checkpoint.json")
    rows = [] if args.fresh or not checkpoint.exists() else json.loads(checkpoint.read_text(encoding="utf-8"))
    if any(r.get("carbon_vacancies", 0) != args.carbon_vacancies for r in rows):
        parser.error("Checkpoint uses a different carbon-vacancy count. Choose a new --output.")
    matching = [r for r in rows if r.get("status") == "ok"
                and r["system"] in systems and r["temperature_K"] in temperatures]
    if any(r["steps"] != args.steps for r in matching):
        parser.error("Checkpoint settings differ from this run. Choose a new --output.")
    completed = {key(r) for r in matching}
    tasks = []
    system_order = all_systems(SEED_SYSTEM_ORDER)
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
                    "carbon_vacancies": args.carbon_vacancies,
                    "steps": args.steps,
                    "base_seed": args.base_seed,
                    "boxsize": args.boxsize,
                    "atom_num": args.atom_num,
                    "msd_interval": args.msd_interval,
                }
            )
    print(f"Pending runs: {len(tasks)}; output: {args.output}", flush=True)
    if args.workers == 1:
        iterator = ((task, run_task(task)) for task in tasks)
        for task, result in iterator:
            rows.append(result)
            save_checkpoint(checkpoint, rows)
            write_excel(args.output, rows, systems, temperatures)
            print(f'completed {task["system"]} {task["temperature"]} K', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_task, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                result = future.result()
                rows.append(result)
                save_checkpoint(checkpoint, rows)
                write_excel(args.output, rows, systems, temperatures)
                print(f'completed {task["system"]} {task["temperature"]} K', flush=True)
    write_excel(args.output, rows, systems, temperatures)
    print(f"Finished: {args.output}")


if __name__ == "__main__":
    main()
