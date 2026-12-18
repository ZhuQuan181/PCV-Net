"""Top-3 dependency selection and mode-relative conditional verification."""

from __future__ import annotations

import numpy as np
import torch

from .memory import VOCAB, DenseMemory, tokens


def counts(index: torch.Tensor, cardinality: int) -> torch.Tensor:
    """Count categorical indices independently for every target position."""
    table = torch.zeros(
        (index.size(1), cardinality),
        device=index.device,
        dtype=torch.float32,
    )
    table.scatter_add_(1, index.T, torch.ones_like(index.T, dtype=table.dtype))
    return table


def lookup(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Gather one entry per target position for each row in a batch."""
    return table.gather(1, index.T).T


def select_edges(dense: DenseMemory, count: int = 3) -> torch.Tensor:
    """Return the top-K dense conditioning positions for all 64 targets."""
    return (2 * dense.link + dense.mask).topk(count, 1).indices.T


SELECTORS = ("learned", "mi", "nearest", "random", "marginal")


@torch.no_grad()
def context_edges(pool, dense, targets, neighbors, selector, seed):
    """Return [K, T] contexts using only the fitting pool."""
    if selector == "learned":
        return select_edges(dense, neighbors)[:, :targets]
    if selector == "marginal":
        return torch.empty((0, targets), dtype=torch.long, device=pool[0].device)
    x = tokens(pool)
    if selector == "mi":
        prob = counts(x, VOCAB) / len(x)
        entropy = -(prob * prob.clamp_min(1e-30).log()).sum(1)
        rows = []
        for i in range(targets):
            joint = counts(VOCAB * x[:, i:i+1] + x, VOCAB**2) / len(x)
            mi = entropy[i] + entropy + (joint * joint.clamp_min(1e-30).log()).sum(1)
            mi[i] = -torch.inf
            rows.append(mi)
        return torch.stack(rows).topk(neighbors, 1).indices.T
    rng = np.random.default_rng(3009 + seed)
    rows = []
    for i in range(targets):
        candidates = np.delete(np.arange(x.size(1)), i)
        if selector == "nearest":
            order = np.argsort(abs(candidates - i), kind="stable")
            rows.append(candidates[order[:neighbors]])
        elif selector == "random":
            rows.append(rng.choice(candidates, neighbors, replace=False))
        else:
            raise ValueError(selector)
    return torch.as_tensor(np.stack(rows).T, device=x.device)


class ConditionalRegret:
    """Mode-relative conditional cost tables used at inference time."""

    def __init__(
        self,
        pool: tuple[torch.Tensor, torch.Tensor],
        edges: torch.Tensor,
        backoff: float = 8.0,
        marginal_smoothing: float = 0.05,
    ):
        if backoff <= 0:
            raise ValueError("backoff must be positive")
        if marginal_smoothing < 0:
            raise ValueError("marginal_smoothing must be non-negative")
        x = tokens(pool)
        width = edges.size(1)
        targets = x[:, :width]
        marginal = (counts(targets, VOCAB) + marginal_smoothing) / (
            len(x) + VOCAB * marginal_smoothing
        )
        self.width = width
        self.edges = edges.detach()
        if edges.size(0) == 0:
            self.regrets = marginal.amax(1, keepdim=True).log() - marginal.log()
            return
        regrets = []
        for source in edges:
            joint = counts(VOCAB * x[:, source] + targets, VOCAB * VOCAB).reshape(
                width, VOCAB, VOCAB
            )
            context_count = joint.sum(2)
            conditional = (
                joint + backoff * marginal[:, None]
            ) / (context_count[:, :, None] + backoff)
            cost = -conditional.log()
            best = cost.amin(2)
            regrets.append((cost - best[:, :, None]).flatten(1))
        self.regrets = torch.stack(regrets, 0).detach()

    def to(self, device: torch.device | str) -> "ConditionalRegret":
        self.edges = self.edges.to(device)
        self.regrets = self.regrets.to(device)
        return self

    @torch.no_grad()
    def __call__(self, data: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        outputs = []
        for batch_x, batch_l in zip(
            data[0].split(4096), data[1].split(4096)
        ):
            x = tokens((batch_x, batch_l))
            targets = x[:, : self.width]
            if self.edges.size(0) == 0:
                outputs.append(lookup(self.regrets, targets))
                continue
            steps = [
                lookup(table, VOCAB * x[:, source] + targets)
                for source, table in zip(self.edges, self.regrets)
            ]
            outputs.append(torch.stack(steps, 1).mean(1))
        return torch.cat(outputs)
