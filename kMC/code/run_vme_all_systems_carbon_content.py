"""Metal-vacancy KMC at 2800 K versus carbon-vacancy content.

Keep this file beside run_vme_all_systems_temperatures.py and the model folder.
Default production grid: 4 systems x VC={100,200,300,400,500,600} x 100000 steps.
"""

import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read

from run_vme_all_systems_temperatures import (
    SEED_SYSTEM_ORDER,
    all_systems,
    composition_text,
    load_fast_module,
    selected_systems,
)

CONTENTS = (100, 200, 300, 400, 500, 600)


def run_task(task):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import joblib
    import torch

    torch.set_num_threads(1)
    workdir = Path(task["workdir"])
    fast = load_fast_module(workdir)
    structure_seed = task["base_seed"] + task["system_index"] * 10000
    carbon_seed = structure_seed + task["carbon_vacancies"]
    metal_vacancy_seed = structure_seed + 9000
    event_seed = structure_seed + int(task["temperature"]) + task["carbon_vacancies"] * 100000
    composition = fast.parse_composition(composition_text(task["system"]))
    atoms = read(Path(task["poscar"]), format="vasp")
    atoms = fast.apply_composition(atoms, composition, structure_seed)
    random.seed(carbon_seed)
    atoms = fast.create_carbon_vacancies(atoms, num_vacancies=task["carbon_vacancies"])
    random.seed(metal_vacancy_seed)
    atoms, vacancy = fast.create_metal_vacancy(atoms)
    atoms.set_positions(np.mod(atoms.positions, atoms.cell.lengths()))
    random.seed(event_seed)
    np.random.seed(event_seed)
    model_vzr = fast.load_model(workdir / "final_VZr_model.pth", workdir / "best_params_VZr.pkl", 50)
    model_vzr_vc = fast.load_model(
        workdir / "final_VZr_VC_model.pth", workdir / "best_params_VZr_VC.pkl", 65
    )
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
        "carbon_vacancies": task["carbon_vacancies"],
        "structure_seed": structure_seed,
        "carbon_seed": carbon_seed,
        "metal_vacancy_seed": metal_vacancy_seed,
        "event_seed": event_seed,
        **result,
    }


def row_key(row):
    return f'{row["system"]}|{int(row["carbon_vacancies"])}'


def save_checkpoint(path, rows):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def write_excel(path, rows, systems, contents):
    good = [r for r in rows if r.get("status") == "ok" and r["system"] in systems
            and r["carbon_vacancies"] in contents]
    good.sort(key=lambda r: (systems.index(r["system"]), contents.index(int(r["carbon_vacancies"]))))
    summary = pd.DataFrame(
        [
            {
                "System": r["system"],
                "Folder": int(r["carbon_vacancies"]),
                "Diffusion Coefficient for Metal": r["diffusion_coefficient"],
                "Correlation Factor for Metal": r["correlation_factor"],
                "Total time": r["total_time"],
                "Jump Frequency for Metal": r["jump_frequency"],
                "Temperature (K)": int(r["temperature_K"]),
                "Steps": r["steps"],
                "Structure seed": r["structure_seed"],
                "Carbon seed": r["carbon_seed"],
                "Metal vacancy seed": r["metal_vacancy_seed"],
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
                columns=[
                    "System",
                    "Temperature (K)",
                    "Steps",
                    "Structure seed",
                    "Carbon seed",
                    "Metal vacancy seed",
                    "Event seed",
                ]
            )
            frame.to_excel(writer, sheet_name=system, index=False)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--poscar", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("all_vme_carbon_content_2800K.xlsx"))
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--temperature", type=int, default=2800)
    parser.add_argument("--contents", default=",".join(map(str, CONTENTS)))
    parser.add_argument("--systems", default="")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--base-seed", type=int, default=20261117)
    parser.add_argument("--boxsize", type=float, default=45.0)
    parser.add_argument("--atom-num", type=int, default=4000)
    parser.add_argument("--msd-interval", type=int, default=1000)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    args.workdir = args.workdir.resolve()
    args.poscar = (args.poscar or (args.workdir / "POSCAR_101010_ZrC")).resolve()
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    contents = [int(x) for x in args.contents.split(",") if x.strip()]
    systems = selected_systems(args.systems)
    checkpoint = args.output.with_suffix(".checkpoint.json")
    rows = [] if args.fresh or not checkpoint.exists() else json.loads(checkpoint.read_text(encoding="utf-8"))
    matching = [r for r in rows if r.get("status") == "ok"
                and r["system"] in systems and r["carbon_vacancies"] in contents]
    if any(r["steps"] != args.steps or r["temperature_K"] != args.temperature for r in matching):
        parser.error("Checkpoint settings differ from this run. Choose a new --output.")
    completed = {row_key(r) for r in matching}
    system_order = all_systems(SEED_SYSTEM_ORDER)
    tasks = []
    for system in systems:
        for content in contents:
            if f"{system}|{content}" in completed:
                continue
            tasks.append(
                {
                    "workdir": str(args.workdir),
                    "poscar": str(args.poscar),
                    "system": system,
                    "system_index": system_order.index(system),
                    "temperature": args.temperature,
                    "carbon_vacancies": content,
                    "steps": args.steps,
                    "base_seed": args.base_seed,
                    "boxsize": args.boxsize,
                    "atom_num": args.atom_num,
                    "msd_interval": args.msd_interval,
                }
            )
    print(f"Pending runs: {len(tasks)}; output: {args.output}", flush=True)
    if args.workers == 1:
        for task in tasks:
            rows.append(run_task(task))
            save_checkpoint(checkpoint, rows)
            write_excel(args.output, rows, systems, contents)
            print(f'completed {task["system"]} VC={task["carbon_vacancies"]}', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_task, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                rows.append(future.result())
                save_checkpoint(checkpoint, rows)
                write_excel(args.output, rows, systems, contents)
                print(f'completed {task["system"]} VC={task["carbon_vacancies"]}', flush=True)
    write_excel(args.output, rows, systems, contents)
    print(f"Finished: {args.output}")


if __name__ == "__main__":
    main()
