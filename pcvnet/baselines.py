"""Classical one-class and anomaly baselines used in the PCV-Net paper."""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .metrics import binary_metrics


METHODS = (
    "ocsvm",
    "iforest",
    "lof",
    "pca",
    "mahalanobis",
    "gmm",
    "ecod",
    "dsvdd",
    "ae",
)
SHALLOW = METHODS[:7]
DEEP = METHODS[7:]
FIT_CAP = 8000
CAL_CAP = 1500


def frequency_fit(
    tr: np.ndarray, ca: np.ndarray, q: np.ndarray, alpha: float = 0.5,
    *, corrected_unseen: bool = False,
):
    """191 features. Preserve the original strict cutoff for historical comparisons."""
    tr = tr.astype(np.int64)
    uni = np.full((64, 256), alpha)
    pair = np.full((63, 256), alpha)
    for index in range(64):
        uni[index] += np.bincount(tr[:, index], minlength=256)
    for index in range(63):
        pair[index] += np.bincount(
            (tr[:, index] * 257 + tr[:, index + 1]) % 256,
            minlength=256,
        )
    ulog = np.log(uni / uni.sum(1, keepdims=True))
    plog = np.log(pair / pair.sum(1, keepdims=True))

    def feats(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.int64)
        u = -ulog[np.arange(64)[None, :], x]
        p = -plog[
            np.arange(63)[None, :],
            (x[:, :-1] * 257 + x[:, 1:]) % 256,
        ]
        if corrected_unseen:
            unseen = (uni[np.arange(64)[None, :], x] == alpha).astype(np.float32)
        else:
            # A zero count attains, but cannot exceed, this upper bound.
            unseen = (u > -np.log(alpha / (alpha * 256 + len(tr)))).astype(np.float32)
        return np.concatenate([u, unseen, p], 1)

    return tuple(feats(value) for value in (tr, ca, q))


def shallow_features(tr: np.ndarray, ca: np.ndarray, q: np.ndarray, *, corrected_unseen=False):
    x, c, z = frequency_fit(tr, ca, q, corrected_unseen=corrected_unseen)
    scaler = StandardScaler().fit(x)
    return scaler.transform(x), scaler.transform(c), scaler.transform(z)


def ecod_scores(
    x: np.ndarray, c: np.ndarray, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    cal = np.zeros(len(c), np.float64)
    out = np.zeros(len(q), np.float64)
    for column in range(x.shape[1]):
        reference = np.sort(x[:, column])
        n = len(reference)
        centered = reference - reference.mean()
        scale = reference.std()
        skew = (
            float((centered**3).mean() / max(scale**3, 1e-12))
            if scale > 0
            else 0.0
        )
        for data, target in ((c, cal), (q, out)):
            left = (
                np.searchsorted(reference, data[:, column], side="right")
                + 0.5
            ) / (n + 1.0)
            right = 1.0 - left + 1.0 / (n + 1.0)
            probability = right if skew >= 0 else left
            target -= np.log(np.clip(probability, 1e-12, 1.0))
    return cal, out


def shallow_scores(
    name: str,
    tr: np.ndarray,
    ca: np.ndarray,
    q: np.ndarray,
    seed: int = 42,
    *, corrected_unseen: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    started = time.monotonic()
    x, c, z = shallow_features(tr, ca, q, corrected_unseen=corrected_unseen)
    if name == "ocsvm":
        model = OneClassSVM(
            kernel="rbf", nu=0.05, gamma="scale"
        ).fit(x)
        cal = -model.decision_function(c)
        out = -model.decision_function(z)
    elif name == "iforest":
        model = IsolationForest(
            n_estimators=300,
            max_samples=min(2048, len(x)),
            random_state=seed,
            n_jobs=-1,
        ).fit(x)
        cal = -model.score_samples(c)
        out = -model.score_samples(z)
    elif name == "lof":
        model = LocalOutlierFactor(
            n_neighbors=min(20, len(x) - 1),
            novelty=True,
            n_jobs=-1,
        ).fit(x)
        cal = -model.score_samples(c)
        out = -model.score_samples(z)
    elif name == "pca":
        model = PCA(
            n_components=0.95, svd_solver="covariance_eigh"
        ).fit(x)
        cz = (c - model.mean_) @ model.components_.T
        qz = (z - model.mean_) @ model.components_.T
        cal = ((c - model.mean_) ** 2).sum(1) - (cz**2).sum(1)
        out = ((z - model.mean_) ** 2).sum(1) - (qz**2).sum(1)
    elif name == "mahalanobis":
        model = LedoitWolf().fit(x)
        cal = model.mahalanobis(c)
        out = model.mahalanobis(z)
    elif name == "gmm":
        model = GaussianMixture(
            n_components=4,
            covariance_type="diag",
            reg_covar=1e-4,
            max_iter=100,
            tol=1e-3,
            random_state=seed,
        ).fit(x)
        cal = -model.score_samples(c)
        out = -model.score_samples(z)
    elif name == "ecod":
        cal, out = ecod_scores(x, c, z)
    else:
        raise ValueError(name)
    return cal, out, time.monotonic() - started


class Encoder(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_ae(
    x: torch.Tensor, epochs: int, seed: int, device: torch.device
) -> AutoEncoder:
    torch.manual_seed(seed)
    model = AutoEncoder().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-5
    )
    loader = DataLoader(TensorDataset(x), batch_size=256, shuffle=True)
    for _ in range(epochs):
        for (batch,) in loader:
            loss = ((model(batch) - batch) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval().requires_grad_(False)


def deep_scores(
    name: str,
    tr: np.ndarray,
    ca: np.ndarray,
    q: np.ndarray,
    seed: int,
    device: str | torch.device = "cuda",
) -> tuple[np.ndarray, np.ndarray, float]:
    device = torch.device(device)
    started = time.monotonic()
    torch.manual_seed(seed)
    x = torch.as_tensor(tr.astype(np.float32) / 255.0, device=device)
    c = torch.as_tensor(ca.astype(np.float32) / 255.0, device=device)
    z = torch.as_tensor(q.astype(np.float32) / 255.0, device=device)
    if name == "ae":
        model = train_ae(x, 40, seed, device)
        with torch.no_grad():
            cal = ((model(c) - c) ** 2).mean(1).cpu().numpy()
            out = ((model(z) - z) ** 2).mean(1).cpu().numpy()
        del model
    else:
        pretrained = train_ae(x, 30, seed, device)
        encoder = Encoder().to(device)
        encoder.load_state_dict(pretrained.encoder.state_dict())
        del pretrained
        with torch.no_grad():
            center = encoder(x).mean(0)
        optimizer = torch.optim.AdamW(
            encoder.parameters(), lr=5e-4, weight_decay=1e-4
        )
        loader = DataLoader(
            TensorDataset(x), batch_size=256, shuffle=True
        )
        for _ in range(20):
            for (batch,) in loader:
                loss = ((encoder(batch) - center) ** 2).sum(1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        encoder.eval().requires_grad_(False)
        with torch.no_grad():
            cal = ((encoder(c) - center) ** 2).sum(1).cpu().numpy()
            out = ((encoder(z) - center) ** 2).sum(1).cpu().numpy()
        del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cal, out, time.monotonic() - started


def sample_rows(
    x: np.ndarray, cap: int, rng: np.random.Generator
) -> np.ndarray:
    if len(x) <= cap:
        return x
    return x[rng.choice(len(x), cap, replace=False)]


def run_classical_task(
    dataset: str,
    protocol: str,
    label: int,
    fold: int | None,
    seed: int,
    tr: np.ndarray,
    ca: np.ndarray,
    q: np.ndarray,
    y: np.ndarray,
    methods: tuple[str, ...],
    device: str | torch.device = "cuda",
    *, corrected_unseen: bool = False,
) -> list[dict]:
    rng = np.random.default_rng(seed + 917)
    tr = sample_rows(tr, FIT_CAP, rng)
    ca = sample_rows(ca, CAL_CAP, rng)
    rows = []
    for method in methods:
        started = time.monotonic()
        try:
            if method in SHALLOW:
                cal, out, _ = shallow_scores(method, tr, ca, q, seed,
                                            corrected_unseen=corrected_unseen)
            else:
                cal, out, _ = deep_scores(
                    method, tr, ca, q, seed, device=device
                )
            threshold = float(np.quantile(cal, 0.95))
            metric = binary_metrics(y, out, threshold)
            metric["train"] = len(tr)
            metric["cal"] = len(ca)
            rows.append(
                dict(
                    dataset=dataset,
                    protocol=protocol,
                    label=int(label),
                    fold=fold,
                    seed=int(seed),
                    method=method,
                    feature=("freq191_corrected" if corrected_unseen else "freq191")
                    if method in SHALLOW
                    else "raw64",
                    metrics=metric,
                    seconds=time.monotonic() - started,
                )
            )
        except Exception as exc:
            rows.append(
                dict(
                    dataset=dataset,
                    protocol=protocol,
                    label=int(label),
                    fold=fold,
                    seed=int(seed),
                    method=method,
                    feature=("freq191_corrected" if corrected_unseen else "freq191")
                    if method in SHALLOW
                    else "raw64",
                    error=repr(exc),
                    seconds=time.monotonic() - started,
                )
            )
    return rows
