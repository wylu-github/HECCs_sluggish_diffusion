#!/usr/bin/env python3
"""Run short metal/carbon vacancy kMC examples with the distributed models.

Uses TiZrHf at 2800 K and 100 jumps by default. These are execution examples,
not converged production diffusion coefficients. No training is performed.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output", type=Path, default=ROOT / "examples/generated/kmc_demo")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for label, script in [
        ("metal", "run_vme_all_systems_temperatures.py"),
        ("carbon", "run_vc_all_systems_temperatures.py"),
    ]:
        filename = output / f"kmc_{label}.xlsx"
        command = [sys.executable, str(ROOT / "kMC/code" / script),
                   "--workdir", str(ROOT / "kMC/model"),
                   "--systems", "TiZrHf", "--temperatures", "2800",
                   "--steps", str(args.steps), "--workers", "1",
                   "--output", str(filename), "--fresh"]
        print(f"Running {label} kMC: TiZrHf, 2800 K, {args.steps} jumps", flush=True)
        started = time.perf_counter()
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        wall_seconds = time.perf_counter() - started
        log = output / f"{label}_demo.log"
        log.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
        if result.returncode:
            print(result.stdout, end="")
            print(result.stderr, file=sys.stderr, end="")
            raise RuntimeError(f"{label} kMC failed. Details: {log}")
        records = json.loads(filename.with_suffix(".checkpoint.json").read_text())
        if len(records) != 1:
            raise ValueError(f"Expected one completed {label} task, got {len(records)}")
        record = records[0]
        if record.get("status") != "ok" or record.get("steps") != args.steps:
            raise ValueError(f"Unexpected completion status for {label}")
        for key in ["diffusion_coefficient", "correlation_factor", "jump_frequency", "total_time"]:
            value = record[key]
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {label} output: {key}={value}")
        reports.append({"mechanism": label, "system": record["system"],
                        "temperature_K": record["temperature_K"], "jumps": record["steps"],
                        "D_m2_per_s": record["diffusion_coefficient"],
                        "correlation_factor": record["correlation_factor"],
                        "jump_frequency_per_s": record["jump_frequency"],
                        "simulated_time_s": record["total_time"],
                        "child_wall_time_s": wall_seconds,
                        "structure_seed": record["structure_seed"],
                        "event_seed": record["event_seed"]})
        print(f"Completed {label} demo in {wall_seconds:.2f} wall-clock seconds", flush=True)
    report = {"purpose": "Software demonstration; not a converged diffusion calculation.",
              "runs": reports}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Outputs: {output}")


if __name__ == "__main__":
    main()
