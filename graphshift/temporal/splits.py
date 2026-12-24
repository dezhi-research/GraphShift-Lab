"""Strict chronological splits for causal dynamic link prediction."""

from __future__ import annotations

from dataclasses import dataclass

from graphshift.seeding import MAX_SEED, validate_seed


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    """Disjoint integer prediction time steps for train, validation, and test."""

    train_steps: tuple[int, ...]
    val_steps: tuple[int, ...]
    test_steps: tuple[int, ...]
    warmup_steps: int
    train_end: int
    val_end: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable split summary."""

        return {
            "train_steps": list(self.train_steps),
            "val_steps": list(self.val_steps),
            "test_steps": list(self.test_steps),
            "warmup_steps": self.warmup_steps,
            "train_end": self.train_end,
            "val_end": self.val_end,
        }

    def step_role(self, timestep: int) -> str:
        """Return the split role of one prediction time step."""

        if timestep in self.train_steps:
            return "train"
        if timestep in self.val_steps:
            return "val"
        if timestep in self.test_steps:
            return "test"
        if timestep < self.warmup_steps:
            return "warmup"
        raise ValueError("timestep is not part of this split.")


def chronological_split(
    num_timesteps: int,
    *,
    train_end: int,
    val_end: int,
    warmup: int = 1,
) -> TemporalSplit:
    """Split future-edge prediction times without shuffling across time.

    Steps ``[warmup, train_end)`` train, ``[train_end, val_end)`` validate,
    and ``[val_end, num_timesteps)`` test. Edges at each prediction time are
    targets; features may only use edges with timestamp strictly before it.
    """

    if isinstance(num_timesteps, bool) or not isinstance(num_timesteps, int):
        raise ValueError("num_timesteps must be an integer.")
    for name, value in (("train_end", train_end), ("val_end", val_end), ("warmup", warmup)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")
    if not 0 <= warmup < train_end < val_end < num_timesteps:
        raise ValueError("Split must satisfy 0 <= warmup < train_end < val_end < num_timesteps.")
    return TemporalSplit(
        train_steps=tuple(range(warmup, train_end)),
        val_steps=tuple(range(train_end, val_end)),
        test_steps=tuple(range(val_end, num_timesteps)),
        warmup_steps=warmup,
        train_end=train_end,
        val_end=val_end,
    )


def resolve_negative_seed(seed: int, timestep: int) -> int:
    """Derive a local negative-sampling seed for one prediction time step."""

    validate_seed(seed)
    return (seed * 1_000_003 + timestep * 97_409 + 17) % (MAX_SEED + 1)
