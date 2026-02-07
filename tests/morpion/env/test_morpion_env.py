"""Unit tests for the Morpion JAX environment."""

import jax.numpy as jnp
import morpion
from morpion import lines


_BOARD_SIZE = 10


def test_make():
    """Environment creation exposes requested board size."""
    env = morpion.make(board_size=_BOARD_SIZE, render_mode=morpion.RenderMode.DISABLED)
    assert env.config.board_size == _BOARD_SIZE


def test_reset():
    """Reset returns populated state and mirrored observation."""
    env = morpion.make(board_size=_BOARD_SIZE, render_mode=morpion.RenderMode.DISABLED)
    state = env.reset()
    obs = env.observe(state)

    cache = env.cache

    assert state.points.shape == (cache.num_points,)
    assert state.segments.shape == (cache.num_segments,)
    assert state.occupancy.shape == (cache.num_lines,)
    assert state.blocked.shape == (cache.num_lines,)
    assert state.move_mask.shape == (cache.num_lines,)
    assert state.move_count.item() == 0
    assert state.done.item() is False

    expected_points = state.points.reshape(cache.board_size, cache.board_size)
    expected_segments = lines.densify_segments(state.segments, cache)

    assert jnp.array_equal(obs.points, expected_points)
    assert jnp.array_equal(obs.segments, expected_segments)
    assert obs.move_count.item() == state.move_count.item()
    assert obs.done.item() == state.done.item()


def test_step():
    """Stepping the environment updates state and yields reward."""
    env = morpion.make(board_size=_BOARD_SIZE, render_mode=morpion.RenderMode.DISABLED)
    state = env.reset()

    legal_idx = jnp.argmax(state.move_mask)
    new_state, reward, done = env.step(state, legal_idx)
    obs = env.observe(new_state)

    assert new_state.move_count.item() == state.move_count.item() + 1
    assert obs.move_count.item() == new_state.move_count.item()
    assert reward.item() == 1.0
    assert done.item() is False

    diff = jnp.sum(new_state.points != state.points)
    assert diff.item() == 1


def test_step_point_and_segment_alignment():
    """Points and segments updated by a move share the same (row, column)."""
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

    prev_segments = lines.densify_segments(state.segments, env.cache)
    next_segments = lines.densify_segments(next_state.segments, env.cache)
    segments_changed = jnp.argwhere(next_segments != prev_segments)
    coords = {tuple(map(int, coord[:2])) for coord in segments_changed}
    assert (y, x) in coords
    assert (x, y) not in coords
