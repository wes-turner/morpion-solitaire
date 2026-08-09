"""End-to-end tests for chunked vmap via run_levels."""

import jax.numpy as jnp
import numpy as np
import pytest

import morpion
from morpion.rendering import RenderMode

from nrpa.orchestrator import run_levels
from nrpa.search import LevelSpec


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=RenderMode.DISABLED)


MAX_MOVES = 180


def _ls(iters, width=1, **kw):
    """Helper to create a LevelSpec."""
    return LevelSpec(iters=iters, width=width, **kw)


class TestChunkedRunLevels:

    def test_chunked_run_levels_matches_unchunked(self, env):
        """Chunked and unchunked produce identical scores via run_levels."""
        specs_full = [_ls(3, 4), _ls(3)]
        specs_chunked = [_ls(3, 4, chunk_size=2), _ls(3)]
        t_full = run_levels(
            level_specs=specs_full, seed=42,
            max_moves=MAX_MOVES, env=env,
        )
        t_chunked = run_levels(
            level_specs=specs_chunked, seed=42,
            max_moves=MAX_MOVES, env=env,
        )
        assert float(t_full.score) == float(t_chunked.score)
        assert int(t_full.length) == int(t_chunked.length)

    @pytest.mark.parametrize("adapt", ["best", "advantage", "softmax"])
    def test_chunked_run_levels_all_adapt_modes(self, env, adapt):
        """Chunked and unchunked produce identical scores for each adapt mode."""
        specs_full = [_ls(2, 4, adapt=adapt), _ls(2)]
        specs_chunked = [_ls(2, 4, adapt=adapt, chunk_size=2), _ls(2)]
        t_full = run_levels(
            level_specs=specs_full, seed=42,
            max_moves=MAX_MOVES, env=env,
        )
        t_chunked = run_levels(
            level_specs=specs_chunked, seed=42,
            max_moves=MAX_MOVES, env=env,
        )
        assert float(t_full.score) == float(t_chunked.score)
        assert int(t_full.length) == int(t_chunked.length)

    def test_chunked_with_outer_width(self, env):
        """Inner level chunked, outer level also has width > 1."""
        specs_full = [_ls(3, 4), _ls(2, 2)]
        specs_chunked = [_ls(3, 4, chunk_size=2), _ls(2, 2)]
        t_full = run_levels(
            level_specs=specs_full, seed=42,
            max_moves=MAX_MOVES, env=env,
        )
        t_chunked = run_levels(
            level_specs=specs_chunked, seed=42,
            max_moves=MAX_MOVES, env=env,
        )
        assert float(t_full.score) == float(t_chunked.score)
        assert int(t_full.length) == int(t_chunked.length)
