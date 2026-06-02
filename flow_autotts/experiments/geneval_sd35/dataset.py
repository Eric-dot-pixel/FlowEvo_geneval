"""Prompt loading and random subset selection for GenEval experiments."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PromptSample:
    """One selected GenEval prompt plus deterministic generation metadata."""

    index: int
    prompt: str
    seed: int
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_metadata_file(dataset_dir: str | Path, split: str = "train") -> list[dict[str, Any]]:
    path = Path(dataset_dir) / f"{split}_metadata.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"metadata file not found: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if str(row.get("prompt", "")).strip()]


def sample_prompt_file(
    dataset_dir: str | Path,
    split: str = "train",
    sample_size: int = 100,
    seed: int = 42,
) -> list[PromptSample]:
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")

    rows = load_metadata_file(dataset_dir=dataset_dir, split=split)
    if sample_size > len(rows):
        raise ValueError(
            f"sample_size={sample_size} is larger than {split} split size={len(rows)}"
        )

    rng = random.Random(seed)
    indices = rng.sample(range(len(rows)), sample_size)
    return [
        PromptSample(
            index=index,
            prompt=str(rows[index]["prompt"]),
            seed=_stable_seed(seed=seed, prompt_index=index, rank=rank),
            metadata=dict(rows[index]),
        )
        for rank, index in enumerate(indices)
    ]


def _stable_seed(seed: int, prompt_index: int, rank: int) -> int:
    return (int(seed) * 1_000_003 + int(prompt_index) * 9_176 + int(rank)) % (2**31 - 1)
