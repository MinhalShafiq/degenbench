"""Thresholds v7 GPU equivalence: compare GPU and CPU labels frame by frame.

    python -m degenbench_gpu.compare CPU.csv GPU.csv [--thresholds leaderboard/thresholds.yaml]

Each CSV has a sibling *_subspaces.csv. A solver's labels match on a frame
when both have the same number of free directions k and the largest principal
angle between the two free subspaces is at most the solver-agreement angle.
Prints per-solver match rates, the agreement-flag match rate, both agreement
rates, and PASS/FAIL against labels.implementation.gpu_equivalence.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from .label_sequence import max_principal_angle_deg


def _read(path: Path):
    rows = {int(r["index"]): r for r in csv.DictReader(open(path))}
    sub = {}
    for r in csv.DictReader(open(path.parent / (path.stem + "_subspaces.csv"))):
        v = np.array([float(r[f"v{c}{k}"]) for c in range(6) for k in range(6)]).reshape(6, 6).T
        sub[(int(r["index"]), r["solver"])] = v
    return rows, sub


def compare(cpu_csv: Path, gpu_csv: Path, max_angle: float):
    cr, cs = _read(cpu_csv)
    gr, gs = _read(gpu_csv)
    common = sorted(set(cr) & set(gr))
    out = {"frames_cpu": len(cr), "frames_gpu": len(gr), "frames_compared": len(common)}
    for solver in ("icp", "gicp"):
        match, mism = 0, []
        for i in common:
            kc, kg = int(cr[i][f"{solver}_k"]), int(gr[i][f"{solver}_k"])
            ang = max_principal_angle_deg(cs[(i, solver)][:, 6 - kc:], gs[(i, solver)][:, 6 - kg:])
            if kc == kg and ang <= max_angle:
                match += 1
            else:
                mism.append(i)
        out[f"{solver}_label_match_rate"] = match / len(common)
        out[f"{solver}_mismatched_frames"] = mism
    flag = sum(cr[i]["solvers_agree"] == gr[i]["solvers_agree"] for i in common)
    out["agreement_flag_match_rate"] = flag / len(common)
    out["agreement_rate_cpu"] = float(np.mean([int(cr[i]["solvers_agree"]) for i in common]))
    out["agreement_rate_gpu"] = float(np.mean([int(gr[i]["solvers_agree"]) for i in common]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cpu_csv", type=Path)
    ap.add_argument("gpu_csv", type=Path)
    ap.add_argument("--thresholds", type=Path, default=Path("leaderboard/thresholds.yaml"))
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.thresholds))
    lab = cfg["labels"]
    eq = lab["implementation"]["gpu_equivalence"]
    r = compare(a.cpu_csv, a.gpu_csv, lab["solver_agreement_max_principal_angle_deg"])
    ok = (r["frames_compared"] == r["frames_cpu"] == r["frames_gpu"]
          and r["icp_label_match_rate"] >= eq["min_label_match_rate"]
          and r["gicp_label_match_rate"] >= eq["min_label_match_rate"]
          and r["agreement_flag_match_rate"] >= eq["min_agreement_flag_match_rate"]
          and abs(r["agreement_rate_gpu"] - r["agreement_rate_cpu"]) <= eq["max_agreement_rate_change"])
    r["thresholds_version"] = cfg["version"]
    r["result"] = "PASS" if ok else "FAIL"
    print(json.dumps(r, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
