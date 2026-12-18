"""Recent tabular anomaly detectors reproduced from authors' repositories."""

from __future__ import annotations

import os
import random
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .baselines import FIT_CAP, CAL_CAP, frequency_fit, sample_rows
from .data import PROJECT_ROOT
from .metrics import binary_metrics


EXTERNAL_RECENT = Path(os.environ.get("PCVNET_EXTERNAL", PROJECT_ROOT / "external_recent"))
METHODS = ("mcm", "disent_ad", "anoddae", "aderh")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def scaled_features(
    tr: np.ndarray, ca: np.ndarray, q: np.ndarray, mode: str, *, corrected_unseen=False
):
    x, c, z = frequency_fit(tr, ca, q, corrected_unseen=corrected_unseen)
    scaler = MinMaxScaler() if mode == "minmax" else StandardScaler()
    x = scaler.fit_transform(x)
    return (
        x.astype(np.float32),
        scaler.transform(c).astype(np.float32),
        scaler.transform(z).astype(np.float32),
    )


def mcm_scores(
    x: np.ndarray, c: np.ndarray, z: np.ndarray, seed: int
):
    root = EXTERNAL_RECENT / "MCM_extracted" / "MCM-main"
    sys.path.insert(0, str(root))
    try:
        from Model.Loss import LossFunction
        from Model.Model import MCM
        from Model.Score import ScoreFunction

        seed_everything(seed)
        cfg = dict(
            data_dim=x.shape[1],
            hidden_dim=256,
            z_dim=128,
            mask_num=15,
            en_nlayers=3,
            de_nlayers=3,
            mask_nlayers=3,
            **{"lambda": 5.0},
            device="cuda",
            epochs=200,
            learning_rate=0.05,
            sche_gamma=0.98,
            batch_size=512,
        )
        model = MCM(cfg).cuda()
        criterion = LossFunction(cfg).cuda()
        scorer = ScoreFunction(cfg).cuda()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=1e-5,
        )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=cfg["sche_gamma"]
        )
        xg = torch.from_numpy(x).cuda()
        best_loss = float("inf")
        best_state = None
        for _ in range(cfg["epochs"]):
            model.train()
            last_loss = None
            for start in range(0, len(xg), cfg["batch_size"]):
                batch = xg[start : start + cfg["batch_size"]]
                pred, _, masks = model(batch)
                loss, _, _ = criterion(batch, pred, masks)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                last_loss = loss.detach()
            value = last_loss.item()
            if value < best_loss:
                best_loss = value
                best_state = {
                    key: tensor.detach().clone()
                    for key, tensor in model.state_dict().items()
                }
            scheduler.step()
        model.load_state_dict(best_state)
        model.eval()

        def score(data: np.ndarray) -> np.ndarray:
            outputs = []
            with torch.no_grad():
                for batch in torch.from_numpy(data).split(4096):
                    pred, _, _ = model(batch.cuda())
                    outputs.append(
                        scorer(batch.cuda(), pred).squeeze(1).cpu().numpy()
                    )
            return np.concatenate(outputs)

        return score(c), score(z)
    finally:
        sys.path.remove(str(root))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def disent_scores(
    x: np.ndarray, c: np.ndarray, z: np.ndarray, seed: int
):
    root = EXTERNAL_RECENT / "Disent-AD" / "Disent-AD-main"
    sys.path.insert(0, str(root))
    try:
        from network.dis_net import DisNet

        seed_everything(seed)
        model = DisNet(dim=128, att_dim=1).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        train = torch.from_numpy(x).float().unsqueeze(-1).cuda()
        best_loss = float("inf")
        best_state = None
        for _ in range(100):
            model.train()
            total = None
            permutation = torch.randperm(len(train), device="cuda")
            for start in range(0, len(train), 512):
                batch = train[permutation[start : start + 512]]
                recon, dis_loss = model(batch)
                loss = recon + dis_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total = (
                    loss.detach()
                    if total is None
                    else total + loss.detach()
                )
            value = (
                total / ((len(train) + 511) // 512)
            ).item()
            if value < best_loss:
                best_loss = value
                best_state = {
                    key: tensor.detach().clone()
                    for key, tensor in model.state_dict().items()
                }
        model.load_state_dict(best_state)
        model.eval()

        def score(data: np.ndarray) -> np.ndarray:
            outputs = []
            with torch.no_grad():
                for batch in (
                    torch.from_numpy(data)
                    .float()
                    .unsqueeze(-1)
                    .split(1024)
                ):
                    outputs.append(model(batch.cuda()).cpu().numpy())
            return np.concatenate(outputs)

        return score(c), score(z)
    finally:
        sys.path.remove(str(root))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def anoddae_scores(
    x: np.ndarray, c: np.ndarray, z: np.ndarray, seed: int
):
    root = EXTERNAL_RECENT / "AnoDDAE" / "AnoDDAE-main"
    sys.path.insert(0, str(root))
    try:
        from src.model import DDAE

        seed_everything(seed)
        model = DDAE(
            input_dim=x.shape[1],
            hidden_dim=[512, 512],
            activation="lrelu",
            num_timesteps=50,
            beta_start=1e-4,
            beta_end=0.02,
            scheduler="linear",
            time_emb_dim=4,
            time_emb_type="sinusoidal",
            epochs=100,
            batch_size=64,
            learning_rate=1e-3,
            device=torch.device("cuda"),
            seed=seed,
        )
        model.fit(torch.from_numpy(x).float())
        cal = model.predict(
            torch.from_numpy(c).float(), noise_seed=seed
        )
        out = model.predict(
            torch.from_numpy(z).float(), noise_seed=seed
        )
        return np.asarray(cal), np.asarray(out)
    finally:
        sys.path.remove(str(root))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def aderh_scores(
    x: np.ndarray, c: np.ndarray, z: np.ndarray, seed: int
):
    root = EXTERNAL_RECENT / "ADERH" / "ADERH-main"
    sys.path.insert(0, str(root))
    try:
        from aderh import ADERH

        model = ADERH(random_state=seed).fit(x)
        return model.decision_function(c), model.decision_function(z)
    finally:
        sys.path.remove(str(root))


def method_scores(
    name: str,
    tr: np.ndarray,
    ca: np.ndarray,
    q: np.ndarray,
    seed: int,
    *, corrected_unseen: bool = False,
):
    mode = "minmax" if name == "aderh" else "standard"
    x, c, z = scaled_features(tr, ca, q, mode, corrected_unseen=corrected_unseen)
    if name == "mcm":
        return mcm_scores(x, c, z, seed)
    if name == "disent_ad":
        return disent_scores(x, c, z, seed)
    if name == "anoddae":
        return anoddae_scores(x, c, z, seed)
    if name == "aderh":
        return aderh_scores(x, c, z, seed)
    raise ValueError(name)


def run_recent_task(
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
    *, corrected_unseen: bool = False,
) -> list[dict]:
    rng = np.random.default_rng(seed + 917)
    tr = sample_rows(tr, FIT_CAP, rng)
    ca = sample_rows(ca, CAL_CAP, rng)
    rows = []
    for method in methods:
        started = time.monotonic()
        try:
            cal, out = method_scores(method, tr, ca, q, seed, corrected_unseen=corrected_unseen)
            threshold = float(np.quantile(cal, 0.95))
            metric = binary_metrics(y, out, threshold)
            rows.append(
                dict(
                    dataset=dataset,
                    protocol=protocol,
                    label=int(label),
                    fold=fold,
                    seed=int(seed),
                    method=method,
                    feature="freq191_corrected" if corrected_unseen else "freq191",
                    train=len(tr),
                    cal=len(ca),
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
                    feature="freq191_corrected" if corrected_unseen else "freq191",
                    train=len(tr),
                    cal=len(ca),
                    error=repr(exc),
                    seconds=time.monotonic() - started,
                )
            )
    return rows
