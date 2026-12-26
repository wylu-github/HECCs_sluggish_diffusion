import json
import logging
import random
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
from ase.io import read, write
from scipy.spatial import cKDTree

from get_feature_ase import (
    get_migration_atom,
    get_neighbor_carbon,
    get_neighbor_in_shell,
    get_neighbor_transition,
    get_neighbor_vac,
    precompute_tree,
)
from migration_energy_nn import MigrationEnergyNN


ELEMENTS = ["Ti", "Zr", "Hf", "Nb", "Ta"]
SCRIPT_DIR = Path(__file__).resolve().parent


RUN_CONFIG = {
    "workdir": str(SCRIPT_DIR),
    "poscar": "POSCAR_101010_ZrC",
    "composition": "Ti=1, Zr=1, Hf=1, Nb=0, Ta=0",
    "steps": 10000,
    "temperature": 2800,
    "carbon_vacancies": 400,
    "seed": 24,
    "boxsize": 45,
    "atom_num": 4000,
    "msd_interval": 1000,
    "log_interval": 1,
    "log_file": "kmc_TiZrHf_VC400.log",
    "trajectory_interval": 0,
    "output_dir": "",
    "write_msd": False,
}


def parse_composition(text):
    if not text:
        return None
    comp = {el: 0.0 for el in ELEMENTS}
    for item in text.split(","):
        key, value = item.split("=")
        key = key.strip()
        if key not in ELEMENTS:
            raise ValueError(f"Unknown element in composition: {key}")
        comp[key] = float(Fraction(value.strip()))
    total = sum(comp.values())
    if total <= 0:
        raise ValueError("Composition sum must be positive")
    return {el: comp[el] / total for el in ELEMENTS}


def composition_counts(n_metal, composition):
    raw = np.array([composition[el] * n_metal for el in ELEMENTS])
    counts = np.floor(raw).astype(int)
    remainder = n_metal - int(counts.sum())
    if remainder:
        order = np.argsort(raw - counts)[::-1]
        counts[order[:remainder]] += 1
    return dict(zip(ELEMENTS, counts.tolist()))


def apply_composition(atoms, composition, seed):
    if composition is None:
        return atoms
    rng = np.random.default_rng(seed)
    atoms = atoms.copy()
    metal_indices = np.array([i for i, atom in enumerate(atoms) if atom.symbol != "C"])
    rng.shuffle(metal_indices)
    counts = composition_counts(len(metal_indices), composition)
    start = 0
    for element in ELEMENTS:
        stop = start + counts[element]
        for idx in metal_indices[start:stop]:
            atoms[int(idx)].symbol = element
        start = stop
    return atoms


def create_carbon_vacancies(atoms, num_vacancies=100, min_distance=3.19):
    if num_vacancies < 0:
        raise ValueError("num_vacancies must be non-negative")
    if num_vacancies == 0:
        return atoms.copy()

    carbon_indices = [i for i, atom in enumerate(atoms) if atom.symbol == "C"]
    if len(carbon_indices) < num_vacancies:
        raise ValueError("Not enough carbon atoms for requested carbon vacancies")

    positions = np.mod(atoms.get_positions()[carbon_indices], atoms.get_cell().lengths())
    tree = cKDTree(positions, boxsize=atoms.get_cell().lengths())
    selected = []

    for _ in range(100):
        order = list(range(len(carbon_indices)))
        random.shuffle(order)
        blocked = np.zeros(len(carbon_indices), dtype=bool)
        selected_local = []

        for local_idx in order:
            if blocked[local_idx]:
                continue
            selected_local.append(local_idx)
            selected.append(carbon_indices[local_idx])
            blocked[tree.query_ball_point(positions[local_idx], r=min_distance - 1e-9)] = True

            if len(selected_local) == num_vacancies:
                keep = [i for i in range(len(atoms)) if i not in selected]
                return atoms[keep]

        selected = []

    raise ValueError(
        f"Could not place {num_vacancies} carbon vacancies with min_distance={min_distance}. "
        "Try reducing min_distance if this concentration is required."
    )


def create_metal_vacancy(atoms):
    metal_indices = [i for i, atom in enumerate(atoms) if atom.symbol != "C"]
    if not metal_indices:
        raise ValueError("No metal atoms found")
    index_to_remove = random.choice(metal_indices)
    vac_site = np.array(atoms[index_to_remove].position, dtype=float)
    keep = [i for i in range(len(atoms)) if i != index_to_remove]
    return atoms[keep], vac_site


def neighbor_shell(tree, coords, cutoff):
    outer = set(tree.query_ball_point(coords, r=cutoff + 0.1))
    inner = set(tree.query_ball_point(coords, r=cutoff - 0.1))
    return list(outer - inner)


def minimum_image_displacement(start, end, boxsize):
    displacement = np.array(end, dtype=float) - np.array(start, dtype=float)
    displacement -= np.round(displacement / boxsize) * boxsize
    return displacement


def periodic_midpoint(start, end, boxsize):
    return np.mod(np.array(start, dtype=float) + 0.5 * minimum_image_displacement(start, end, boxsize), boxsize)


def opposite_periodic_site(center, site, boxsize):
    displacement = minimum_image_displacement(center, site, boxsize)
    return np.mod(np.array(center, dtype=float) - displacement, boxsize)


def get_jump_sites(atoms, tree, vac_site):
    neighbor = get_neighbor_in_shell(tree, vac_site, cutoff=3.18)
    sites = np.array([atoms[i].position for i in neighbor], dtype=float)
    return neighbor, sites


def extract_features_me(atoms, tree, vac1_site, vac2_site):
    return np.concatenate(
        [
            get_migration_atom(atoms, vac2_site, tree=tree),
            get_neighbor_vac(atoms, tree, vac1_site),
            get_neighbor_vac(atoms, tree, vac2_site),
            get_neighbor_transition(atoms, tree, vac1_site, vac2_site),
        ]
    )


def extract_features_me_c(atoms, tree, vac1_site, vac2_site, carbon_site):
    return np.concatenate(
        [
            get_migration_atom(atoms, vac2_site, tree=tree),
            get_neighbor_vac(atoms, tree, vac1_site),
            get_neighbor_vac(atoms, tree, vac2_site),
            get_neighbor_transition(atoms, tree, vac1_site, vac2_site),
            get_neighbor_carbon(atoms, tree, carbon_site),
        ]
    )


def load_model(model_path, params_path, input_size):
    params = joblib.load(params_path)
    hidden_size = params["hidden_size"]
    # Legacy models were trained as two linear layers; refitted models record
    # fit_method and use the ReLU hidden activation.
    use_relu = "fit_method" in params
    model = MigrationEnergyNN(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=1,
        use_relu=use_relu,
    )
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location="cpu"))
    model.eval()
    return model


def predict(model, scaler, features):
    features_std = scaler.transform(np.asarray(features, dtype=float))
    with torch.no_grad():
        return model(torch.tensor(features_std, dtype=torch.float32)).numpy().flatten()


def calculate_diffusion_coefficient(msd, total_time):
    if total_time <= 0:
        return np.nan
    return msd / (6 * total_time) * 1e-20


def calculate_correlation_factor(atom_num, msd, step):
    squared_jump_distance = 2.25**2 * 2
    return (atom_num * msd) / (step * squared_jump_distance)


def calculate_jump_frequency(step, atom_num, total_time):
    if total_time <= 0:
        return np.nan
    return step / atom_num / total_time


def choose_event(probabilities):
    cumulative = np.cumsum(probabilities, dtype=np.float64)
    if not np.isfinite(cumulative[-1]) or cumulative[-1] <= 0:
        raise FloatingPointError("Invalid total probability for metal-vacancy jump")
    threshold = min(np.random.rand() * cumulative[-1], np.nextafter(cumulative[-1], 0.0))
    return int(np.searchsorted(cumulative, threshold, side="right"))


def update_unwrapped_position(old_position, vacancy_site, boxsize):
    old_position = np.array(old_position, dtype=float)
    displacement = np.array(vacancy_site, dtype=float) - old_position
    displacement -= np.round(displacement / boxsize) * boxsize
    return old_position + displacement


def kmc_simulation_fast(
    atoms,
    boxsize,
    vac_site,
    atom_num,
    model_vzr,
    model_vzr_vc,
    scaler_vzr,
    scaler_vzr_vc,
    num_steps=100000,
    temperature=2800,
    msd_interval=1000,
    log_interval=0,
    trajectory_interval=0,
    output_dir=None,
):
    k_b = 8.617333262145e-5
    beta = 1 / (k_b * temperature)
    attempt_frequency = 1.039e13
    total_time = 0.0

    metal_indices = [atom.index for atom in atoms if atom.symbol != "C"]
    trajectories = {i: np.array(atoms[i].position, dtype=float) for i in metal_indices}
    initial = {i: pos.copy() for i, pos in trajectories.items()}
    sq_disp = {i: 0.0 for i in metal_indices}
    sq_sum = 0.0
    msd_records = []

    xyz_path = None
    if output_dir and trajectory_interval > 0:
        xyz_path = Path(output_dir) / "KMC_Me_C_fast.xyz"
        write(xyz_path, atoms, format="xyz", append=False)

    for step in range(num_steps):
        tree = precompute_tree(atoms, boxsize)
        neighbor, sites = get_jump_sites(atoms, tree, vac_site)

        if len(sites) == 0:
            raise RuntimeError("No available jump sites found")

        if len(neighbor_shell(tree, vac_site, 2.25)) == 6:
            features = [extract_features_me(atoms, tree, vac_site, site) for site in sites]
            migration_energies = predict(model_vzr, scaler_vzr, features)
            energy_branches = np.array(["VZr"] * len(sites), dtype=object)
            branch_counts = {"VZr": len(sites), "VZr_VC": 0}
        else:
            energies = np.empty(len(sites), dtype=float)
            energy_branches = np.empty(len(sites), dtype=object)
            vzr_indices = []
            vzr_features = []
            vzr_vc_indices = []
            vzr_vc_features = []
            for site_index, site in enumerate(sites):
                if len(neighbor_shell(tree, site, 2.25)) == 6:
                    vzr_indices.append(site_index)
                    vzr_features.append(extract_features_me(atoms, tree, vac_site, site))
                    continue

                transition_site = periodic_midpoint(vac_site, site, boxsize)
                carbon = neighbor_shell(tree, transition_site, 1.59)
                carbon_neighbor = [idx for idx in carbon if atoms[idx].symbol == "C"]
                if not carbon_neighbor:
                    raise RuntimeError(
                        "No carbon neighbor found for the VZr_VC branch; "
                        "this matches a feature-extraction inconsistency instead of silently "
                        "falling back to the VZr model."
                    )

                carbon_neighbor_site = atoms[carbon_neighbor[0]].position
                carbon_site = opposite_periodic_site(transition_site, carbon_neighbor_site, boxsize)
                vzr_vc_indices.append(site_index)
                vzr_vc_features.append(extract_features_me_c(atoms, tree, vac_site, site, carbon_site))
            if vzr_features:
                energies[vzr_indices] = predict(model_vzr, scaler_vzr, vzr_features)
                energy_branches[vzr_indices] = "VZr"
            if vzr_vc_features:
                energies[vzr_vc_indices] = predict(model_vzr_vc, scaler_vzr_vc, vzr_vc_features)
                energy_branches[vzr_vc_indices] = "VZr_VC"
            migration_energies = energies
            branch_counts = {"VZr": len(vzr_indices), "VZr_VC": len(vzr_vc_indices)}

        jump_rates = attempt_frequency * np.exp(-beta * migration_energies)
        total_jump_rate = float(np.sum(jump_rates))
        probabilities = jump_rates / total_jump_rate

        event_index = choose_event(probabilities)
        selected_site = np.array(sites[event_index], dtype=float)
        selected_index = neighbor[event_index]
        selected_species = atoms[selected_index].symbol
        delta_time = (1 / total_jump_rate) * np.log(1 / np.random.rand())
        total_time += float(delta_time)

        if log_interval > 0 and ((step + 1) % log_interval == 0 or step == 0):
            logging.info(
                "Step %4d | Total time: %.4e s | Delta time: %.4e s | "
                "Migration atom: %-2s | Migration energy: %.4f eV | "
                "Model branch: %s | Candidate branches VZr/VZr_VC: %d/%d | "
                "Vac1 position: %s | Selected site: %s | Jump rate: %.4e",
                step + 1,
                total_time,
                delta_time,
                selected_species,
                migration_energies[event_index],
                energy_branches[event_index],
                branch_counts["VZr"],
                branch_counts["VZr_VC"],
                np.array(vac_site).tolist(),
                selected_site.tolist(),
                probabilities[event_index],
            )

        new_unwrapped = update_unwrapped_position(trajectories[selected_index], vac_site, boxsize)
        old_sq = sq_disp[selected_index]
        new_sq = float(np.sum((new_unwrapped - initial[selected_index]) ** 2))
        trajectories[selected_index] = new_unwrapped
        sq_disp[selected_index] = new_sq
        sq_sum += new_sq - old_sq

        atoms[selected_index].position = np.array(vac_site)
        vac_site = selected_site

        if msd_interval > 0 and ((step + 1) % msd_interval == 0 or step + 1 == num_steps):
            msd_records.append((step + 1, total_time, sq_sum / atom_num))

        if xyz_path and (step + 1) % trajectory_interval == 0:
            write(xyz_path, atoms, format="xyz", append=True)

    final_msd = sq_sum / atom_num
    return {
        "diffusion_coefficient": calculate_diffusion_coefficient(final_msd, total_time),
        "correlation_factor": calculate_correlation_factor(atom_num, final_msd, num_steps),
        "jump_frequency": calculate_jump_frequency(num_steps, atom_num, total_time),
        "final_msd": final_msd,
        "total_time": total_time,
        "steps": num_steps,
        "msd_records": msd_records,
    }


def prepare_atoms(poscar, composition, carbon_vacancies, seed):
    random.seed(seed)
    np.random.seed(seed)
    atoms = read(poscar, format="vasp")
    atoms = apply_composition(atoms, composition, seed)
    atoms = create_carbon_vacancies(atoms, num_vacancies=carbon_vacancies)
    atoms, vac_site = create_metal_vacancy(atoms)
    atoms.set_positions(np.mod(atoms.get_positions(), atoms.get_cell().lengths()))
    return atoms, vac_site


def run_once(args):
    workdir = Path(args.workdir)
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    composition = parse_composition(args.composition)
    atoms, vac_site = prepare_atoms(
        workdir / args.poscar,
        composition,
        carbon_vacancies=args.carbon_vacancies,
        seed=args.seed,
    )

    model_vzr = load_model(workdir / "final_VZr_model.pth", workdir / "best_params_VZr.pkl", 50)
    model_vzr_vc = load_model(workdir / "final_VZr_VC_model.pth", workdir / "best_params_VZr_VC.pkl", 65)
    scaler_vzr = joblib.load(workdir / "scaler_VZr.pkl")
    scaler_vzr_vc = joblib.load(workdir / "scaler_VZr_VC.pkl")

    start = time.time()
    result = kmc_simulation_fast(
        atoms,
        boxsize=args.boxsize,
        vac_site=vac_site,
        atom_num=args.atom_num,
        model_vzr=model_vzr,
        model_vzr_vc=model_vzr_vc,
        scaler_vzr=scaler_vzr,
        scaler_vzr_vc=scaler_vzr_vc,
        num_steps=args.steps,
        temperature=args.temperature,
        msd_interval=args.msd_interval,
        log_interval=args.log_interval,
        trajectory_interval=args.trajectory_interval,
        output_dir=args.output_dir,
    )
    result["run_time_seconds"] = time.time() - start
    result["seed"] = args.seed
    result["composition"] = composition

    logging.info(
        "summary steps=%d temperature=%.1f seed=%d composition=%s "
        "diffusion_coefficient=%.8e correlation_factor=%.6f "
        "jump_frequency=%.8f final_msd=%.8f total_time=%.8e run_time_seconds=%.3f",
        result["steps"],
        args.temperature,
        args.seed,
        composition,
        result["diffusion_coefficient"],
        result["correlation_factor"],
        result["jump_frequency"],
        result["final_msd"],
        result["total_time"],
        result["run_time_seconds"],
    )

    if args.output_dir and args.write_msd:
        msd_path = Path(args.output_dir) / "msd_fast.csv"
        pd.DataFrame(result["msd_records"], columns=["step", "time_s", "msd"]).to_csv(msd_path, index=False)
    result.pop("msd_records", None)
    return result


def main():
    args = SimpleNamespace(**RUN_CONFIG)
    logging.basicConfig(filename=args.log_file, level=logging.INFO, format="%(asctime)s - %(message)s")
    print(json.dumps(run_once(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
