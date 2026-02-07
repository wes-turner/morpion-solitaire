"""Unit tests for morpion.lines."""

import numpy as np
import pytest

import jax.numpy as jnp

from morpion import lines
from morpion.lines_cache import StructuredCache, build_cache
from morpion.types import Line

BOARD_SIZE = 15
LINE_LENGTH = 5


def _sample_cache(board_size: int = BOARD_SIZE,
                  line_length: int = LINE_LENGTH) -> StructuredCache:
    return build_cache(board_size, line_length)


def test_build_cache_shapes_and_counts():
    cache = _sample_cache()

    assert cache.points_of_line.shape == (cache.num_lines, LINE_LENGTH)
    assert cache.segments_of_line.shape == (cache.num_lines, LINE_LENGTH - 1)
    assert cache.blockers_of_line.shape[0] == cache.num_lines
    assert cache.lines_of_point.shape == (cache.num_points, cache.max_point_lines)
    assert cache.line_of_id.shape == (cache.num_lines, 3)
    assert cache.id_of_line.shape == (BOARD_SIZE, BOARD_SIZE, 4)
    assert cache.segment_of_id.shape == (cache.num_segments, 3)
    assert cache.valid_segment_ids.ndim == 1


def test_starting_point_ids_match_dense_cross():
    flat_ids = lines.starting_point_ids(BOARD_SIZE)
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    ys = np.array(flat_ids) // BOARD_SIZE
    xs = np.array(flat_ids) % BOARD_SIZE
    board[ys, xs] = 255

    expected = {(offset[1] + (BOARD_SIZE - 9) // 2, offset[0] + (BOARD_SIZE - 9) // 2)
                for offset in lines.INITIAL_PT_OFFSETS}
    actual = {tuple(coord) for coord in np.argwhere(board == 255)}
    assert actual == expected


def test_find_hole_finds_unfilled_slot():
    cache = _sample_cache()
    points = jnp.zeros((cache.num_points,), dtype=jnp.uint8)

    line_id = 0
    line_points = cache.points_of_line[line_id]
    filled_points = line_points[:-1]
    points = points.at[filled_points].set(jnp.uint8(1))

    line_info = cache.line_of_id[line_id]
    hole = lines.find_hole(jnp.int32(line_id), points, cache)
    assert int(hole) == int(line_points[-1])


def test_update_segments_marks_expected_segments():
    cache = _sample_cache()
    segments = jnp.zeros((cache.num_segments,), dtype=jnp.bool_)
    line_id = 3
    seg_ids = cache.segments_of_line[line_id]

    updated = lines.update_segments(segments, line_id, cache)
    assert jnp.all(updated[seg_ids])
    remainder = jnp.delete(jnp.arange(cache.num_segments), seg_ids)
    assert not jnp.any(updated[remainder])


def test_update_occupancy_respects_valid_mask():
    cache = _sample_cache()
    occupancy = jnp.zeros((cache.num_lines,), dtype=jnp.uint8)

    point_id = cache.points_of_line[5, 0]
    updated = lines.update_occupancy(occupancy, point_id, cache)
    mask = cache.lines_of_point[point_id] >= 0
    assert int(jnp.sum(updated)) == int(jnp.sum(mask))


def test_update_occupancy_ignores_sentinel_slot():
    cache = _sample_cache()
    occupancy = jnp.zeros((cache.num_lines,), dtype=jnp.uint8)

    point_id = 1  # contains sentinel entries but no genuine line id 0
    assert cache.lines_of_point[point_id][0] == 1  # sanity: first entry is valid
    updated = lines.update_occupancy(occupancy, jnp.int32(point_id), cache)

    assert int(updated[0]) == 0


def test_update_blocked_sets_only_valid_lines():
    cache = _sample_cache()
    blocked = jnp.zeros((cache.num_lines,), dtype=jnp.bool_)

    raw = cache.blockers_of_line[10]
    updated = lines.update_blocked(blocked, jnp.int32(10), cache)
    mask = raw >= 0
    assert jnp.all(updated[raw[mask]])


def test_update_blocked_ignores_sentinel_slot():
    cache = _sample_cache()
    blocked = jnp.zeros((cache.num_lines,), dtype=jnp.bool_)

    line_id = 0  # blockers contain sentinels but no genuine line id 0
    blockers = cache.blockers_of_line[line_id]
    assert 0 not in blockers[blockers >= 0]

    updated = lines.update_blocked(blocked, jnp.int32(line_id), cache)

    assert not bool(updated[0])


def test_directional_segments_adds_forward_and_reverse():
    cache = _sample_cache()
    segments = jnp.zeros((cache.num_segments,), dtype=jnp.bool_)

    line_id = 12
    seg_ids = cache.segments_of_line[line_id]
    segments = lines.update_segments(segments, line_id, cache)

    dense = lines.densify_segments(segments, cache)
    line_info = cache.line_of_id[line_id]
    origin_y, origin_x, direction = map(int, line_info)

    assert dense[origin_y, origin_x, direction]
    dx, dy = lines.DIR_VEC[direction]
    opp_dir = direction + 4
    assert dense[origin_y + int(dy), origin_x + int(dx), opp_dir]


def test_compute_move_mask_matches_manual_condition():
    cache = _sample_cache()
    occupancy = jnp.zeros((cache.num_lines,), dtype=jnp.uint8)
    blocked = jnp.zeros((cache.num_lines,), dtype=jnp.bool_)

    line_id = 7
    occupancy = occupancy.at[line_id].set(LINE_LENGTH - 1)
    mask = lines.compute_move_mask(occupancy, blocked, LINE_LENGTH)
    assert mask[line_id]

    blocked = blocked.at[line_id].set(True)
    mask = lines.compute_move_mask(occupancy, blocked, LINE_LENGTH)
    assert not bool(mask[line_id])


def test_find_hole_matches_line_geometry():
    cache = _sample_cache()
    state_points = jnp.zeros((cache.num_points,), dtype=jnp.uint8)
    line = Line(x=3, y=10, direction=2)
    line_id = int(cache.id_of_line[line.y, line.x, line.direction])
    line_points = cache.points_of_line[line_id]
    state_points = state_points.at[line_points[:-1]].set(jnp.uint8(2))

    point_id = int(lines.find_hole(jnp.int32(line_id), state_points, cache))
    expected_point = int(line_points[-1])
    assert point_id == expected_point
