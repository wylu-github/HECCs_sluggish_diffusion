#!/usr/bin/env python3
"""CPU inference on real feature rows using the distributed migration models.

This is a software demonstration, not an independent test-set evaluation.
It does not train models or overwrite the supplied weights/scalers.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=10)
    p.add_argument("--output", type=Path, default=ROOT / "examples/generated/barrier_predictions.csv")
    args = p.parse_args()
    if args.rows <= 0:
        p.error("--rows must be positive")
    torch.set_num_threads(1)
    started = time.perf_counter()
    rows = []
    for label in ("VZr", "VZr_VC", "VC"):
        directory = ROOT / "ML" / f"model_{label}"
        spec = importlib.util.spec_from_file_location(f"barrier_{label}", directory / "migration_energy_nn.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        params = joblib.load(directory / f"best_params_{label}.pkl")
        scaler = joblib.load(directory / f"scaler_{label}.pkl")
        table = pd.read_excel(directory / "features.xlsx").head(args.rows)
        features = table.iloc[:, 1:-1].to_numpy(dtype=float)
        model = module.MigrationEnergyNN(features.shape[1], params["hidden_size"], 1)
        model.load_state_dict(torch.load(directory / f"final_{label}_model.pth",
                                         map_location="cpu", weights_only=True))
        model.eval()
        with torch.no_grad():
            prediction = model(torch.tensor(scaler.transform(features), dtype=torch.float32)).numpy().ravel()
        for (_, row), value in zip(table.iterrows(), prediction):
            rows.append({"model": label, "configuration_id": str(row.iloc[0]),
                         "DFT_barrier_eV": float(row.iloc[-1]),
                         "predicted_barrier_eV": float(value)})
    result = pd.DataFrame(rows)
    if not np.isfinite(result[["DFT_barrier_eV", "predicted_barrier_eV"]].to_numpy()).all():
        raise ValueError("Non-finite energy in demo output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    summary = {"rows": len(result), "models": 3,
               "elapsed_seconds_excluding_imports": time.perf_counter() - started,
               "interpretation": "Inference demo on existing dataset rows; not an independent benchmark."}
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(result.to_string(index=False))
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
