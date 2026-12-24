"""Shared seed validation so every random process has an explicit, bounded seed."""

from __future__ import annotations

MAX_SEED = 2_147_483_647


def validate_seed(seed: int) -> int:
    """Return ``seed`` unchanged when it is an integer in ``[0, MAX_SEED]``.

    A bounded, non-negative seed keeps CLI, web, configuration, and test inputs
    consistent and avoids platform-specific overflows in random generators.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}.")
    return seed
