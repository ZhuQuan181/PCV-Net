"""Final PCV-Net detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .conditional import ConditionalRegret, SELECTORS, context_edges
from .memory import (
    WIDTH,
    DenseMemory,
    SparseMemory,
    read_memory,
    train_dense as train_dense_memory,
    train_sparse as train_sparse_memory,
)


def _quantile95(values: torch.Tensor) -> float:
    return float(
        np.quantile(values.detach().cpu().numpy().astype(float), 0.95)
    )


CALIBRATIONS = ("full", "raw", "standardize", "rectify", "global")
BRANCHES = ("dense", "sparse", "verification")


def _canonical_branches(branches: tuple[str, ...] | list[str] | str) -> tuple[str, ...]:
    if isinstance(branches, str):
        requested = tuple(part.strip() for part in branches.split("+") if part.strip())
    else:
        requested = tuple(branches)
    unknown = set(requested) - set(BRANCHES)
    if unknown:
        raise ValueError(f"Unknown branches: {sorted(unknown)}")
    if not requested:
        raise ValueError("At least one branch is required.")
    return tuple(branch for branch in BRANCHES if branch in requested)


class PCVNet:
    """Three-stage PCV-Net with learned routes and position-wise calibration."""

    def __init__(
        self,
        device: str | torch.device | None = None,
        targets: int = 32,
        neighbors: int = 3,
        marginal_smoothing: float = 0.05,
        backoff: float = 8.0,
        verification_weight: float = 2.0,
        branches: tuple[str, ...] | list[str] | str = BRANCHES,
        selector: str = "learned",
        calibration: str = "full",
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.targets = int(targets)
        self.neighbors = int(neighbors)
        self.marginal_smoothing = float(marginal_smoothing)
        self.backoff = float(backoff)
        self.verification_weight = float(verification_weight)
        if not 1 <= self.targets <= WIDTH or not 1 <= self.neighbors < WIDTH:
            raise ValueError("Expected 1..64 targets and 1..63 non-self neighbors.")
        if selector not in SELECTORS or calibration not in CALIBRATIONS:
            raise ValueError("Invalid selector or calibration mode")
        self.selector = selector
        self.calibration = calibration
        self.seed = 42
        self.branches = _canonical_branches(branches)
        self.dense: DenseMemory | None = None
        self.sparse: SparseMemory | None = None
        self.conditional: ConditionalRegret | None = None
        self.mu: list[torch.Tensor] | None = None
        self.center: torch.Tensor | None = None
        self.sd: torch.Tensor | None = None
        self.threshold: float | None = None
        self.loss: dict[str, list[float]] = {}

    def _require_fitted(self) -> None:
        if self.threshold is None:
            raise RuntimeError("Call fit() before scoring.")
        if "dense" in self.branches and self.dense is None:
            raise RuntimeError("Dense memory is not trained.")
        if "sparse" in self.branches and self.sparse is None:
            raise RuntimeError("Sparse memory is not trained.")
        if "verification" in self.branches and self.conditional is None:
            raise RuntimeError("Verification tables are not fitted.")

    @torch.no_grad()
    def _fields(
        self, data: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        values = []
        for branch in self.branches:
            if branch == "dense":
                values.append(read_memory(self.dense, data))
            elif branch == "sparse":
                values.append(read_memory(self.sparse, data))
            else:
                values.append(self.conditional(data))
        return tuple(values)

    def _positive_means(
        self, fields: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        if self.calibration in ("raw", "standardize"):
            return torch.stack([v.mean(1) for v in fields], 1)
        return torch.stack(
            [
                (value - mean).clamp_min(0).mean(1)
                for value, mean in zip(fields, self.mu)
            ],
            1,
        )

    def _evidence(self, raw: torch.Tensor) -> torch.Tensor:
        z = raw if self.calibration in ("raw", "rectify") else (raw - self.center) / self.sd
        weights = {
            "dense": 1.0,
            "sparse": 1.0,
            "verification": self.verification_weight,
        }
        return z * torch.as_tensor(
            [weights[branch] for branch in self.branches],
            device=z.device,
            dtype=z.dtype,
        )

    def _total(self, evidence: torch.Tensor) -> torch.Tensor:
        return evidence.sum(1)

    def _calibrate(
        self, cal: tuple[torch.Tensor, torch.Tensor]
    ) -> "PCVNet":
        if len(cal[0]) < 5:
            raise ValueError("Insufficient calibration data.")
        fields = self._fields(cal)
        self.mu = [v.mean() if self.calibration == "global" else v.mean(0) for v in fields]
        raw = self._positive_means(fields)
        self.center = raw.mean(0)
        self.sd = raw.std(0, unbiased=False).clamp_min(1e-7)
        scores = self._total(self._evidence(raw))
        self.threshold = _quantile95(scores)
        return self

    def fit_components(
        self,
        pool: tuple[torch.Tensor, torch.Tensor],
        seed: int = 42,
        train_dense: bool = True,
        train_sparse: bool = True,
    ) -> "PCVNet":
        if len(pool[0]) < 2:
            raise ValueError("Insufficient fitting data.")
        pool = (pool[0].to(self.device), pool[1].to(self.device))
        # A new fit invalidates every statistic from the previous split.
        self.threshold = self.mu = self.center = self.sd = None
        self.conditional = self.dense = self.sparse = None
        self.seed = int(seed)
        self.loss = {}
        if train_dense:
            self.dense, dense_loss = train_dense_memory(
                pool, seed=seed, device=self.device
            )
            self.loss["paired"] = dense_loss
        if train_sparse:
            self.sparse, sparse_loss = train_sparse_memory(
                pool, seed=seed, device=self.device
            )
            self.loss["sparse"] = sparse_loss
        return self

    def build_view(
        self,
        pool: tuple[torch.Tensor, torch.Tensor],
        cal: tuple[torch.Tensor, torch.Tensor],
        branches: tuple[str, ...] | list[str] | str | None = None,
        targets: int | None = None,
        neighbors: int | None = None,
        marginal_smoothing: float | None = None,
        backoff: float | None = None,
        verification_weight: float | None = None,
        selector: str | None = None,
        calibration: str | None = None,
    ) -> "PCVNet":
        """Calibrate a view that reuses the already trained memory components."""
        active = self.branches if branches is None else _canonical_branches(branches)
        selector = self.selector if selector is None else selector
        if "verification" in active and selector == "learned" and self.dense is None:
            raise RuntimeError("The verification branch requires dense memory.")
        if "dense" in active and self.dense is None:
            raise RuntimeError("Dense memory is not trained.")
        if "sparse" in active and self.sparse is None:
            raise RuntimeError("Sparse memory is not trained.")

        view = self.__class__(
            device=self.device,
            targets=self.targets if targets is None else targets,
            neighbors=self.neighbors if neighbors is None else neighbors,
            marginal_smoothing=(
                self.marginal_smoothing
                if marginal_smoothing is None
                else marginal_smoothing
            ),
            backoff=self.backoff if backoff is None else backoff,
            verification_weight=(
                self.verification_weight
                if verification_weight is None
                else verification_weight
            ),
            branches=active,
            selector=selector,
            calibration=self.calibration if calibration is None else calibration,
        )
        view.seed = self.seed
        view.dense = self.dense
        view.sparse = self.sparse
        view.loss = self.loss
        if "verification" in active:
            view._fit_tables((pool[0].to(self.device), pool[1].to(self.device)))
        cal = (cal[0].to(self.device), cal[1].to(self.device))
        return view._calibrate(cal)

    def _fit_tables(self, pool):
        edges = context_edges(pool, self.dense, self.targets, self.neighbors,
                              self.selector, self.seed)
        self.conditional = ConditionalRegret(
            pool, edges, backoff=self.backoff, marginal_smoothing=self.marginal_smoothing
        )

    def fit(
        self,
        pool: tuple[torch.Tensor, torch.Tensor],
        cal: tuple[torch.Tensor, torch.Tensor],
        seed: int = 42,
    ) -> "PCVNet":
        if len(pool[0]) < 2 or len(cal[0]) < 5:
            raise ValueError("Insufficient fit or calibration data.")
        pool = (pool[0].to(self.device), pool[1].to(self.device))
        cal = (cal[0].to(self.device), cal[1].to(self.device))
        self.fit_components(
            pool,
            seed=seed,
            train_dense="dense" in self.branches or (
                "verification" in self.branches and self.selector == "learned"
            ),
            train_sparse="sparse" in self.branches,
        )
        if "verification" in self.branches:
            self._fit_tables(pool)
        return self._calibrate(cal)

    @torch.no_grad()
    def contributions(
        self, data: tuple[torch.Tensor, torch.Tensor]
    ) -> np.ndarray:
        self._require_fitted()
        data = (data[0].to(self.device), data[1].to(self.device))
        raw = self._positive_means(self._fields(data))
        return (
            self._evidence(raw).detach().cpu().numpy().astype(float)
        )

    @torch.no_grad()
    def score(self, data: tuple[torch.Tensor, torch.Tensor]) -> np.ndarray:
        # Use the same dtype and reduction as threshold calibration, including ties.
        self._require_fitted()
        data = (data[0].to(self.device), data[1].to(self.device))
        raw = self._positive_means(self._fields(data))
        return self._total(self._evidence(raw)).cpu().numpy().astype(float)

    def predict(self, data: tuple[torch.Tensor, torch.Tensor]) -> np.ndarray:
        self._require_fitted()
        return self.score(data) > self.threshold

    def save(self, path: str | Path) -> None:
        self._require_fitted()
        payload = {
            "class": self.__class__.__name__,
            "selector": self.selector,
            "calibration": self.calibration,
            "seed": self.seed,
            "targets": self.targets,
            "neighbors": self.neighbors,
            "marginal_smoothing": self.marginal_smoothing,
            "backoff": self.backoff,
            "verification_weight": self.verification_weight,
            "branches": list(self.branches),
            "dense": None if self.dense is None else self.dense.state_dict(),
            "sparse": None if self.sparse is None else self.sparse.state_dict(),
            "edges": (
                None if self.conditional is None else self.conditional.edges.cpu()
            ),
            "regrets": (
                None if self.conditional is None else self.conditional.regrets.cpu()
            ),
            "mu": [value.cpu() for value in self.mu],
            "center": self.center.cpu(),
            "sd": self.sd.cpu(),
            "threshold": float(self.threshold),
        }
        torch.save(payload, path)

    @classmethod
    def load(
        cls, path: str | Path, device: str | torch.device | None = None
    ) -> "PCVNet":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(device=device, selector=payload.get("selector", "learned"),
                    calibration=payload.get("calibration", "full"))
        model.seed = int(payload.get("seed", 42))
        model.targets = int(payload["targets"])
        model.neighbors = int(payload["neighbors"])
        model.marginal_smoothing = float(payload.get("marginal_smoothing", 0.05))
        model.backoff = float(payload.get("backoff", 8.0))
        model.verification_weight = float(payload.get("verification_weight", 2.0))
        model.branches = _canonical_branches(payload.get("branches", BRANCHES))
        if payload["dense"] is not None:
            model.dense = DenseMemory().to(device)
            model.dense.load_state_dict(payload["dense"])
        if payload["sparse"] is not None:
            model.sparse = SparseMemory().to(device)
            model.sparse.load_state_dict(payload["sparse"])
        if payload["edges"] is not None:
            edges = payload["edges"].to(device)
            regrets = payload["regrets"].to(device)
            model.conditional = ConditionalRegret.__new__(ConditionalRegret)
            model.conditional.width = int(edges.size(1))
            model.conditional.edges = edges
            model.conditional.regrets = regrets
        for memory in (model.dense, model.sparse):
            if memory is not None:
                memory.eval().requires_grad_(False)
        model.mu = [value.to(device) for value in payload["mu"]]
        model.center = payload["center"].to(device)
        model.sd = payload["sd"].to(device)
        model.threshold = float(payload["threshold"])
        return model
