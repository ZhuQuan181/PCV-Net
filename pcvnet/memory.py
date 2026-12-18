"""Dual-memory branches and byte-prefix encoding for PCV-Net."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 64
VOCAB = 257
EMBED_DIM = 16


def tokens(data: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Map a padded byte batch to 0..256 symbols, with 256 denoting padding."""
    x, lengths = data
    if x.ndim != 2 or lengths.shape != (x.shape[0],):
        raise ValueError("Expected bytes [N, L] and valid lengths [N].")
    if x.shape[1] < WIDTH:
        x = F.pad(x.long(), (0, WIDTH - x.shape[1]), value=VOCAB - 1)
    positions = torch.arange(WIDTH, device=x.device)
    return torch.where(positions < lengths[:, None], x[:, :WIDTH].long(), VOCAB - 1)


class SparseMemory(nn.Module):
    """Six-neighbor sparse context branch."""

    def __init__(self, width: int = WIDTH, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.table = nn.Embedding(width * VOCAB, embed_dim)
        self.bias = nn.Embedding(width * VOCAB, 1)
        nn.init.zeros_(self.bias.weight)
        self.register_buffer("offset", torch.arange(width) * VOCAB)
        self.register_buffer(
            "peers",
            torch.stack(
                [torch.arange(width) ^ bit for bit in (1, 2, 4, 8, 16, 32)],
                1,
            ),
        )
        self.key = nn.Linear(embed_dim, embed_dim, bias=False)
        self.link = nn.Parameter(torch.zeros(width, 6))

    def context(self, x: torch.Tensor) -> torch.Tensor:
        values = self.table(x + self.offset)
        weights = self.link.softmax(1)
        return self.key(
            (values[:, self.peers] * weights[None, :, :, None]).sum(2)
        )

    def logit(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        indices = x + self.offset
        return (
            self.bias(indices).squeeze(-1)
            + (self.table(indices) * context).sum(2) * self.table.embedding_dim ** -0.5
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logit(x, self.context(x))


class DenseMemory(SparseMemory):
    """All-position dense context branch with a trainable 64x64 link matrix."""

    def __init__(self, width: int = WIDTH, embed_dim: int = EMBED_DIM):
        super().__init__(width=width, embed_dim=embed_dim)
        self.link = nn.Parameter(torch.zeros(width, width))
        mask = torch.zeros(width, width)
        mask.fill_diagonal_(-torch.inf)
        self.register_buffer("mask", mask)

    def context(self, x: torch.Tensor) -> torch.Tensor:
        values = self.table(x + self.offset)
        weights = (self.link * 2 + self.mask).softmax(1)
        return self.key(weights @ values)


def _adamw(model: nn.Module, lr: float, device: torch.device) -> torch.optim.AdamW:
    kwargs = {"lr": lr, "weight_decay": 0.01}
    if device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(model.parameters(), **kwargs)


def train_dense(
    pool: tuple[torch.Tensor, torch.Tensor],
    seed: int,
    steps: int = 120,
    device: torch.device | None = None,
) -> tuple[DenseMemory, list[float]]:
    """Train the dense memory for 120 replacement-contrast steps."""
    if device is None:
        device = pool[0].device
    torch.manual_seed(seed)
    model = DenseMemory().to(device)
    optimizer = _adamw(model, 0.03, device)
    x = tokens(pool)
    curve: list[torch.Tensor] = []
    for _ in range(steps):
        batch = x[torch.randint(len(x), (256,), device=x.device)]
        context = model.context(batch)
        good = model.logit(batch, context)
        bad = model.logit(batch.roll(1, 0), context)
        loss = (F.softplus(-good) + F.softplus(bad)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        curve.append(loss.detach())
    return model.eval().requires_grad_(False), torch.stack(curve).tolist()


def train_sparse(
    pool: tuple[torch.Tensor, torch.Tensor],
    seed: int,
    steps: int = 100,
    device: torch.device | None = None,
) -> tuple[SparseMemory, list[float]]:
    """Train the sparse memory with uniform target replacement."""
    if device is None:
        device = pool[0].device
    torch.manual_seed(seed)
    model = SparseMemory().to(device)
    optimizer = _adamw(model, 0.03, device)
    x = tokens(pool)
    curve: list[torch.Tensor] = []
    for _ in range(steps):
        batch = x[torch.randint(len(x), (256,), device=x.device)]
        context = model.context(batch)
        # Retain the original random stream for the published training seeds.
        # The old sampler consumed a uniform draw for an always-true mask.
        torch.rand(batch.shape, device=x.device)
        replacement = torch.randint_like(batch, VOCAB)
        loss = (
            F.softplus(-model.logit(batch, context))
            + F.softplus(model.logit(replacement, context))
        ).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        curve.append(loss.detach())
    return model.eval().requires_grad_(False), torch.stack(curve).tolist()


def read_memory(
    model: nn.Module,
    data: tuple[torch.Tensor, torch.Tensor],
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Return negative compatibility logits for every position and row."""
    x, lengths = data
    return torch.cat(
        [
            -model(tokens((batch_x, batch_l)))
            for batch_x, batch_l in zip(
                x.split(chunk_size), lengths.split(chunk_size)
            )
        ]
    )
