"""Run one-class tasks on the paper's processed records, without refitting on queries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import (
    CAL_CAP, DEFAULT_DATA_ROOT, DEFAULT_PROTOCOL_ROOT, FIT_CAP, SEEDS, SETS,
    buckets, load_file_protocol, make_tensors, select_rows, select_test, split_dataset,
)
from .conditional import SELECTORS
from .detector import CALIBRATIONS, PCVNet
from .metrics import binary_metrics


def split_tasks(split, protocol, seed, labels, device):
    """Each task uses all query classes, even when only one known label is requested."""
    if protocol == "fixed":
        query = select_test(split, device)
        for label, (fit, cal, _) in split.parts.items():
            if labels is None or label in labels:
                yield (label, select_rows(split, fit, device), select_rows(split, cal, device),
                       query, split.test_labels != label)
        return

    # Never renumber the folds when running only a subset of seeds.
    fold = SEEDS.index(seed)
    groups = {}
    queries = []
    for label, (idx, _, _) in split.parts.items():
        group = buckets(split.train_x[idx, :64])
        groups[label] = group
        queries.append(idx[group == fold][:1000])
    ids = np.concatenate(queries)
    query = select_rows(split, ids, device)
    for label, (idx, _, _) in split.parts.items():
        if labels is not None and label not in labels:
            continue
        group = groups[label]
        fit = idx[(group != fold) & (group != fold + 5)]
        cal = idx[group == fold + 5][:CAL_CAP]
        if protocol == "matched" and len(fit) > FIT_CAP:
            rng = np.random.default_rng(seed + 917)
            fit = fit[rng.choice(len(fit), FIT_CAP, replace=False)]
        yield (label, select_rows(split, fit, device), select_rows(split, cal, device),
               query, split.train_labels[ids] != label)


def capture_tasks(cohort, labels, device):
    query = make_tensors(cohort.query_x, cohort.query_lengths, device)
    for task in cohort.tasks:
        if labels is None or task.label in labels:
            yield (task.label, make_tensors(task.train_x, task.train_lengths, device),
                   make_tensors(task.cal_x, task.cal_lengths, device), query,
                   cohort.query_labels != task.label)


def summarize(rows):
    """Average tasks within datasets, then datasets within runs. Metrics are fractions."""
    if not rows:
        raise ValueError("No tasks selected")
    runs = {}
    for row in rows:
        run = runs.setdefault(row["seed"], {})
        key = row["dataset"], row["label"]
        if key in run:
            raise ValueError(f"Duplicate task {key}")
        run[key] = row["metrics"]
    if any(set(run) != set(next(iter(runs.values()))) for run in runs.values()):
        raise ValueError("Inconsistent task coverage across seeds")
    datasets = sorted({row["dataset"] for row in rows})
    summary = {}
    for metric in ("f1", "auc", "recall", "fpr"):
        values = [float(np.mean([
            np.mean([m[metric] for (ds, _), m in run.items() if ds == dataset])
            for dataset in datasets
        ])) for run in runs.values()]
        summary[metric] = {"mean": float(np.mean(values)),
                           "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    return summary


def evaluate_dataset(args, dataset, emit):
    capture = args.protocol in ("file", "mixed", "temporal")
    if capture:
        cohort = load_file_protocol(dataset, args.data_root, args.protocol_root,
                                    protocol=args.protocol)
    else:
        split = split_dataset(args.data_root / dataset)
    for seed in args.seeds:
        tasks = (capture_tasks(cohort, args.labels, args.device) if capture else
                 split_tasks(split, args.protocol, seed, args.labels, args.device))
        seen = set()
        for label, pool, cal, query, unknown in tasks:
            seen.add(label)
            if not unknown.any() or unknown.all():
                raise ValueError(f"{dataset} label {label}: need both query classes")
            net = PCVNet(device=args.device, branches=args.branches,
                         selector=args.selector, calibration=args.calibration,
                         neighbors=args.neighbors).fit(pool, cal, seed)
            scores = net.score(query)
            emit(dict(dataset=dataset, protocol=args.protocol, label=label, seed=seed,
                      selector=net.selector, calibration=net.calibration,
                      model="pcvnet", branches=net.branches, neighbors=net.neighbors,
                      fold=SEEDS.index(seed) if args.protocol in ("grouped", "matched") else None,
                      train=len(pool[0]), cal=len(cal[0]), heldout=len(unknown),
                      known=int((~unknown).sum()),
                      metrics=binary_metrics(unknown, scores, net.threshold)))
            del net
        if not seen or (args.labels and seen != set(args.labels)):
            raise ValueError(f"{dataset}: requested known label unavailable for {args.protocol}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True,
                        choices=("fixed", "grouped", "matched", "file", "mixed", "temporal"))
    parser.add_argument("--datasets", nargs="+", choices=SETS, default=SETS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--labels", nargs="+", type=int)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--protocol-root", type=Path, default=DEFAULT_PROTOCOL_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--branches", default="dense+sparse+verification")
    parser.add_argument("--selector", choices=SELECTORS, default="learned")
    parser.add_argument("--calibration", choices=CALIBRATIONS, default="full")
    parser.add_argument("--neighbors", type=int, default=3)
    parser.add_argument("--output", type=Path, help="New JSONL file for per-task results")
    args = parser.parse_args()
    rows = []
    output = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output = args.output.open("x", encoding="utf8")

    def emit(row):
        rows.append(row)
        line = json.dumps(row, allow_nan=False)
        if output:
            print(line, file=output, flush=True)
        print(line, flush=True)

    try:
        for dataset in args.datasets:
            evaluate_dataset(args, dataset, emit)
        print(json.dumps({"tasks": len(rows), "summary": summarize(rows)}, allow_nan=False))
    finally:
        if output:
            output.close()


if __name__ == "__main__":
    main()
