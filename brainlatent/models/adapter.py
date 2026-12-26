"""Subject-specific adapters: voxels R^{N_s} -> token sequence R^{T x d}.

A dense linear N_s -> T*d has N_s*T*d parameters (~4e9 for N_s=15k, T=256, d=1024),
so the default is the low-rank factorisation N_s -> r -> T*d (rank r configurable,
`rank: null` gives the full-rank layer).

With `shared_up: true` the r -> T*d up-projection is shared by all subjects and only
the N_s -> r down-projection is subject-specific. That makes a new subject's adapter
tiny (useful for low-data Stage 3); it is off by default to match the spec.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def subject_key(subject: int) -> str:
    return f"subj{int(subject):02d}"


class SubjectAdapter(nn.Module):
    def __init__(self, n_voxels: int, n_tokens: int, dim: int, rank: int | None = 256,
                 dropout: float = 0.0, up: nn.Linear | None = None):
        super().__init__()
        self.n_voxels, self.n_tokens, self.dim, self.rank = n_voxels, n_tokens, dim, rank
        self.drop = nn.Dropout(dropout)
        if rank is None:
            self.down = nn.Linear(n_voxels, n_tokens * dim)
            self.up = None
        else:
            self.down = nn.Linear(n_voxels, rank)
            # A shared `up` is owned by the bank. Bypass nn.Module registration so its
            # parameters are not counted (or frozen/unfrozen) as part of this adapter.
            self.__dict__["_shared_up"] = up
            self.up = None if up is not None else nn.Linear(rank, n_tokens * dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        x = self.down(self.drop(v))
        if self.rank is not None:
            up = self.up if self.up is not None else self._shared_up
            x = up(x)
        return self.norm(x.view(v.shape[0], self.n_tokens, self.dim))


class AdapterBank(nn.Module):
    """One adapter per subject, in a ModuleDict keyed 'subjXX'."""

    def __init__(self, n_voxels: dict[int, int], n_tokens: int, dim: int, rank: int | None = 256,
                 dropout: float = 0.0, shared_up: bool = False):
        super().__init__()
        self.n_tokens, self.dim, self.rank, self.dropout = n_tokens, dim, rank, dropout
        self.shared_up = nn.Linear(rank, n_tokens * dim) if (shared_up and rank is not None) else None
        self.adapters = nn.ModuleDict()
        for s, n in sorted(n_voxels.items()):
            self.add_subject(s, n)

    def add_subject(self, subject: int, n_voxels: int) -> SubjectAdapter:
        key = subject_key(subject)
        if key in self.adapters:
            raise ValueError(f"adapter for {key} already exists")
        a = SubjectAdapter(n_voxels, self.n_tokens, self.dim, self.rank, self.dropout, up=self.shared_up)
        self.adapters[key] = a
        return a

    @property
    def subjects(self) -> list[int]:
        return sorted(int(k[4:]) for k in self.adapters)

    def n_voxels(self) -> dict[int, int]:
        return {int(k[4:]): a.n_voxels for k, a in self.adapters.items()}

    def __getitem__(self, subject: int) -> SubjectAdapter:
        return self.adapters[subject_key(subject)]

    def forward(self, v: torch.Tensor, subject: int) -> torch.Tensor:
        return self[subject](v)
