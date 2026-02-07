"""Tests for rendering edge cases."""

from typing import Any, List, Tuple

import jax.numpy as jnp

import morpion
from morpion import lines
from morpion import rendering


class _FakeMonitor:
    width = 1920
    height = 1080


def test_render_handles_horizontal_segment(monkeypatch):
    """Rendering a state with segments should not raise enum errors."""
    monkeypatch.setattr(rendering.screeninfo, "get_monitors", lambda: [_FakeMonitor()])

    env = morpion.make(board_size=10, render_mode=morpion.RenderMode.RGB)
    state = env.reset()

    frame = env.render(state)
    assert frame is not None


class _RecordingViewer(rendering.MorpionViewer):
    """Test viewer that records points and segments instead of drawing."""

    def __init__(self, grid_size: int) -> None:
        super().__init__(grid_size=grid_size, render_mode=morpion.RenderMode.RGB)
        self.recorded_points: List[Tuple[int, int]] = []
        self.recorded_segments: List[Tuple[int, int]] = []

    def _paint_background_grid(self) -> None:  # pragma: no cover - test stub
        return None

    def _paint_point(self, loc: Tuple[int, int], value: int) -> None:
        if value:
            self.recorded_points.append(loc)

    def _paint_segment(self, pt: Tuple[int, int], direction: Any) -> None:
        self.recorded_segments.append(pt)


def test_paint_state_points_use_xy_order():
    """Renderer places new points at the expected (x, y) location."""
    env = morpion.make(board_size=10, render_mode=morpion.RenderMode.DISABLED)
    state0 = env.reset()
    x, y, direction = 4, 8, 2
    line_id = env.cache.id_of_line[y, x, direction]
    hole_id = lines.find_hole(line_id, state0.points, env.cache)
    y, x = jnp.divmod(hole_id, env.cache.board_size)
    state, _, _ = env.step(state0, line_id)

    viewer = _RecordingViewer(grid_size=env.config.board_size)
    observation = env.observe(state)

    viewer._paint_state(observation)

    expected = jnp.stack([x, y])
    recorded = jnp.asarray(viewer.recorded_points)
    matches = jnp.all(recorded == expected, axis=1)
    assert bool(jnp.any(matches))


def test_paint_state_segments_use_xy_order():
    """Renderer draws segments originating at the expected (x, y) location."""
    env = morpion.make(board_size=10, render_mode=morpion.RenderMode.DISABLED)
    state0 = env.reset()
    x, y, direction = 4, 8, 2
    line_id = env.cache.id_of_line[y, x, direction]
    hole_id = lines.find_hole(line_id, state0.points, env.cache)
    y, x = jnp.divmod(hole_id, env.cache.board_size)
    state, _, _ = env.step(state0, line_id)

    viewer = _RecordingViewer(grid_size=env.config.board_size)
    observation = env.observe(state)

    viewer._paint_state(observation)

    expected = jnp.stack([x, y])
    recorded = jnp.asarray(viewer.recorded_segments)
    matches = jnp.all(recorded == expected, axis=1)
    assert bool(jnp.any(matches))
