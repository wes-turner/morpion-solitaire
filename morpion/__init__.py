"""Public API for the Morpion JAX environment."""

from .env.morpion_env import MorpionEnv
from .lines import compute_dense_segments
from .lines_cache import build_cache
from .rendering import RenderMode
from .types import EnvConfig, State


def make(board_size: int = 4,
         render_mode: RenderMode = RenderMode.INTERACTIVE) -> MorpionEnv:
    """Creates a Morpion environment.

    Args:
        board_size: The size of the board (board_size x board_size).

    Returns:
        A MorpionEnv instance.
    """
    config = EnvConfig(board_size=board_size)
    cache = build_cache(board_size, config.line_length)
    return MorpionEnv(config, cache, render_mode=render_mode)


__all__ = [
    "MorpionEnv",
    "EnvConfig",
    "State",
    "RenderMode",
    "make",
    "build_cache",
    "compute_dense_segments",
]
