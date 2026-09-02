"""Unit tests for the Morpion JAX environment."""

import jax
import jax.numpy as jnp
import morpion


_BOARD_SIZE = 10


def _assert_same_state(actual, expected):
    """Assert two States match on every leaf.

    Walks the pytree rather than naming fields, so a field added to `State`
    later is covered without touching this helper. That matters here: any new
    field needs its own neutralisation in `step(active=)`, and these tests are
    what would catch one that did not get it.
    """
    mismatched = [
        jax.tree_util.keystr(path)
        for path, equal in jax.tree_util.tree_flatten_with_path(
            jax.tree.map(jnp.array_equal, actual, expected))[0]
        if not equal
    ]
    assert not mismatched, f"State differs at: {mismatched}"


def test_make():
    """Environment creation exposes requested board size."""
    env = morpion.make(board_size=_BOARD_SIZE, render_mode=morpion.RenderMode.DISABLED)
    assert env.config.board_size == _BOARD_SIZE


def test_reset():
    """Reset returns populated state with correct shapes."""
    env = morpion.make(board_size=_BOARD_SIZE, render_mode=morpion.RenderMode.DISABLED)
    state = env.reset()

    cache = env.cache

    assert state.points.shape == (cache.num_points,)
    assert state.occupancy.shape == (cache.num_lines,)
    assert state.blocked.shape == (cache.num_lines,)
    assert state.move_mask.shape == (cache.num_lines,)
    assert state.move_count.item() == 0
    assert state.done.item() is False


def test_step():
    """Stepping the environment updates state and yields reward."""
    env = morpion.make(board_size=_BOARD_SIZE, render_mode=morpion.RenderMode.DISABLED)
    state = env.reset()

    legal_idx = jnp.argmax(state.move_mask)
    new_state, reward, done = env.step(state, legal_idx)

    assert new_state.move_count.item() == state.move_count.item() + 1
    assert reward.item() == 1.0
    assert done.item() is False

    diff = jnp.sum(new_state.points != state.points)
    assert diff.item() == 1


def test_step_point_alignment():
    """Point placed by a move is at the expected (row, column)."""
    env = morpion.make(board_size=_BOARD_SIZE, render_mode=morpion.RenderMode.DISABLED)
    state = env.reset()

    legal_idx = jnp.argmax(state.move_mask)
    next_state, _, _ = env.step(state, legal_idx)

    prev_points = state.points.reshape(env.cache.board_size, env.cache.board_size)
    next_points = next_state.points.reshape(env.cache.board_size, env.cache.board_size)
    changed = jnp.argwhere(next_points != prev_points)
    assert changed.shape == (1, 2)
    y, x = map(int, changed[0])

    assert next_points[y, x] == next_state.move_count


def test_inactive_step_leaves_state_unchanged():
    """`active=False` neutralises every scatter, so the state does not move.

    This is the contract `rollout_scan_neutral` relies on to gate a fixed-step
    scan without a full-width select. It holds because each field is
    neutralised at its own scatter: `occupancy` adds 0, `blocked` maxes False,
    and `points` writes back the value already at the index.
    """
    env = morpion.make(board_size=_BOARD_SIZE, render_mode=morpion.RenderMode.DISABLED)
    state = env.reset()

    legal_idx = jnp.argmax(state.move_mask)
    frozen, _, _ = env.step(state, legal_idx, active=jnp.array(False))

    _assert_same_state(frozen, state)


def test_active_step_matches_default_step():
    """`active=True` is exactly the ungated path.

    Without this, the gated and ungated branches could diverge and only the
    gated one is exercised by the scan rollout.
    """
    env = morpion.make(board_size=_BOARD_SIZE, render_mode=morpion.RenderMode.DISABLED)
    state = env.reset()

    legal_idx = jnp.argmax(state.move_mask)
    default, _, _ = env.step(state, legal_idx)
    gated, _, _ = env.step(state, legal_idx, active=jnp.array(True))

    _assert_same_state(gated, default)
