"""Dataset loading and the fixed, grouped, matched and file-holdout protocols."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(
    os.environ.get("PCVNET_DATA", PROJECT_ROOT / "data" / "processed")
)
DEFAULT_PROTOCOL_ROOT = Path(
    os.environ.get("PCVNET_PROTOCOLS", PROJECT_ROOT / "protocols")
)
SETS = ("USTC-2016", "ISCX-SERVICE", "ISCX-TOR")
SEEDS = (42, 123, 3407, 2024, 2025)
FIT_CAP = 8000
CAL_CAP = 1500


def load_pickle(path: str | Path):
    with Path(path).open("rb") as file:
        return pickle.load(file)


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def padded_data(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load byte arrays padded to 1024, lengths and labels."""
    rows = load_pickle(path)
    x = np.zeros((len(rows), 1024), dtype=np.uint8)
    lengths = np.empty(len(rows), dtype=np.int64)
    labels = np.empty(len(rows), dtype=np.int64)
    for index, (payload, length, label) in enumerate(rows):
        usable = min(len(payload), int(length), 1024)
        if usable <= 0:
            raise ValueError((path, index, usable))
        x[index, :usable] = payload[:usable]
        lengths[index] = usable
        labels[index] = int(label)
    return x, lengths, labels


@dataclass
class SplitDataset:
    train_x: np.ndarray
    train_lengths: np.ndarray
    train_labels: np.ndarray
    test_x: np.ndarray
    test_lengths: np.ndarray
    test_labels: np.ndarray
    parts: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]


def split_dataset(dataset_dir: str | Path) -> SplitDataset:
    """Fixed split with partition seed 520, including exact test-overlap removal."""
    dataset_dir = Path(dataset_dir)
    test_x, test_lengths, test_labels = padded_data(
        next(dataset_dir.glob("*test.pkl"))
    )
    train_x, train_lengths, train_labels = padded_data(
        next(dataset_dir.glob("*train.pkl"))
    )
    seen = {
        hashlib.blake2b(row, digest_size=16).digest() for row in test_x
    }
    permutation = np.random.default_rng(520).permutation(len(train_x))
    keep: list[int] = []
    for row_index in permutation:
        digest = hashlib.blake2b(
            train_x[row_index], digest_size=16
        ).digest()
        if digest not in seen:
            keep.append(row_index)
            seen.add(digest)
    retained = np.asarray(keep, dtype=np.int64)
    parts: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for label in np.unique(train_labels):
        indices = retained[train_labels[retained] == label]
        per_part = min(1500, len(indices) // 6)
        if per_part < 5:
            raise ValueError((int(label), len(indices)))
        parts[int(label)] = (
            indices[2 * per_part :],  # fitting
            indices[:per_part],  # calibration
            indices[per_part : 2 * per_part],  # development
        )
    return SplitDataset(
        train_x=train_x,
        train_lengths=train_lengths,
        train_labels=train_labels,
        test_x=test_x,
        test_lengths=test_lengths,
        test_labels=test_labels,
        parts=parts,
    )


def buckets(prefixes: np.ndarray) -> np.ndarray:
    """Hash 64-byte prefixes into ten deterministic buckets."""
    return np.asarray(
        [
            int.from_bytes(
                hashlib.blake2b(row, digest_size=8).digest(), "little"
            )
            % 10
            for row in prefixes
        ],
        dtype=np.int64,
    )


def make_tensors(
    x: np.ndarray,
    lengths: np.ndarray,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.as_tensor(np.asarray(x), device=device),
        torch.as_tensor(np.asarray(lengths), device=device),
    )


def select_rows(
    split: SplitDataset,
    indices: np.ndarray,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    return make_tensors(
        split.train_x[indices, :64],
        split.train_lengths[indices],
        device,
    )


def select_test(
    split: SplitDataset,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    return make_tensors(
        split.test_x[:, :64], split.test_lengths, device
    )


@dataclass
class FileTask:
    dataset: str
    label: int
    train_x: np.ndarray
    cal_x: np.ndarray
    train_lengths: np.ndarray
    cal_lengths: np.ndarray


@dataclass
class FileProtocol:
    dataset: str
    query_x: np.ndarray
    query_labels: np.ndarray
    tasks: list[FileTask]
    query_lengths: np.ndarray


def _first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("None of the expected protocol files exist: "
                            + ", ".join(map(str, paths)))


def load_file_protocol(
    dataset: str,
    data_root: str | Path | None = None,
    protocol_root: str | Path | None = None,
    verify_hashes: bool = True,
    protocol: str = "file",
) -> FileProtocol:
    """Use identical file-eligible tasks and queries for all three controls."""
    if protocol not in ("file", "mixed", "temporal"):
        raise ValueError(protocol)
    key = "time" if protocol == "temporal" else protocol
    data_root = Path(data_root or DEFAULT_DATA_ROOT)
    protocol_root = Path(protocol_root or DEFAULT_PROTOCOL_ROOT)
    train_path = next((data_root / dataset).glob("*train.pkl"))
    indices_path = _first_existing(
        protocol_root / "indices" / f"indices_{dataset}.json",
        PROJECT_ROOT / "results" / "invariance" / f"indices_{dataset}.json",
    )
    plan_path = _first_existing(
        protocol_root / "source" / f"plan_{dataset}.json"
    )
    inputs_path = protocol_root / "trace" / "inputs.json"

    if verify_hashes and inputs_path.exists():
        expected = json.loads(inputs_path.read_text(encoding="utf8")).get(
            train_path.name
        )
        actual = file_sha256(train_path)
        if expected != actual:
            raise ValueError(
                f"{train_path.name} SHA-256 mismatch: {actual} != {expected}"
            )

    indices = json.loads(indices_path.read_text(encoding="utf8"))
    plan_labels = json.loads(plan_path.read_text(encoding="utf8"))["labels"]
    raw_rows = load_pickle(train_path)

    query_ids = {i for entry in indices.values() for i in entry["q"]}
    needed: set[int] = set()
    for entry in indices.values():
        needed.update(entry["q"])
        if "file" in entry:
            fit, cal = entry[key]["tr"], entry[key]["ca"]
            if set(fit).intersection(cal) or query_ids.intersection(fit) or query_ids.intersection(cal):
                raise ValueError("Overlapping fit, calibration or query indices")
            needed.update(fit)
            needed.update(cal)
    cache = {
        index: np.asarray(raw_rows[index][0][:64], dtype=np.uint8).tobytes().ljust(64, b"\0")
        for index in needed
    }
    lengths = {i: min(64, len(raw_rows[i][0]), int(raw_rows[i][1])) for i in needed}
    labels = {i: int(raw_rows[i][2]) for i in needed}
    del raw_rows

    def valid(ids):
        return np.asarray([lengths[i] for i in ids], dtype=np.int64)

    def pack(row_indices: list[int], expected: str | None = None) -> np.ndarray:
        payload = b"".join(cache[index] for index in row_indices)
        if expected is not None:
            actual = hashlib.sha256(payload).hexdigest()
            if actual != expected:
                raise ValueError(
                    f"{dataset} digest mismatch: {actual} != {expected}"
                )
        return (
            np.frombuffer(payload, dtype=np.uint8)
            .reshape(-1, 64)
            .copy()
        )

    query_parts: list[np.ndarray] = []
    query_lengths = []
    query_labels_parts: list[np.ndarray] = []
    tasks: list[FileTask] = []
    for label_key, entry in indices.items():
        label = int(label_key)
        info = plan_labels[label_key]
        query_x = pack(entry["q"], info["query_digest"])
        if any(labels[i] != label for i in entry["q"]):
            raise ValueError("Query label mismatch")
        query_lengths.append(valid(entry["q"]))
        query_parts.append(query_x)
        query_labels_parts.append(
            np.full(len(query_x), label, dtype=np.int64)
        )
        if "file" not in entry:
            continue
        condition = info["conditions"][key]
        if key == "file" and condition.get("query_flow_overlap", 0) != 0:
            raise ValueError("Reported query flow overlap in file holdout")
        if any(labels[i] != label for i in entry[key]["tr"] + entry[key]["ca"]):
            raise ValueError("Expected known-class fitting and calibration rows")
        train_x = pack(entry[key]["tr"], condition["train"])
        cal_x = pack(entry[key]["ca"], condition["cal"])
        tasks.append(
            FileTask(
                dataset=dataset,
                label=label,
                train_x=train_x,
                cal_x=cal_x,
                train_lengths=valid(entry[key]["tr"]),
                cal_lengths=valid(entry[key]["ca"]),
            )
        )
    return FileProtocol(
        dataset=dataset,
        query_x=np.concatenate(query_parts),
        query_labels=np.concatenate(query_labels_parts),
        tasks=tasks,
        query_lengths=np.concatenate(query_lengths),
    )
