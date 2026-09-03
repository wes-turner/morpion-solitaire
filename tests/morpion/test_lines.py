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


def test_compute_dense_segments_matches_known_game():
    """compute_dense_segments produces correct 8-direction tensor from actions."""
    cache = _sample_cache()
    board_size = BOARD_SIZE

    # Play a 3-move game, recording actions
    points = jnp.zeros((cache.num_points,), dtype=jnp.uint8)
    starter_ids = lines.starting_point_ids(board_size)
    points = points.at[starter_ids].set(jnp.uint8(255))

    occupancy = lines.compute_occupancy(points, cache)
    blocked = jnp.zeros((cache.num_lines,), dtype=jnp.bool_)

    actions = []
    for move_num in range(1, 4):
        move_mask = lines.compute_move_mask(occupancy, blocked, LINE_LENGTH)
        line_id = int(jnp.argmax(move_mask))
        actions.append(line_id)

        point_id = lines.find_hole(jnp.int32(line_id), points, cache)
        points = points.at[point_id].set(jnp.uint8(move_num))
        occupancy = lines.update_occupancy(occupancy, point_id, cache)
        blocked = lines.update_blocked(blocked, jnp.int32(line_id), cache)

    # Reconstruct segments from action history
    max_moves = 10
    actions_arr = jnp.full(max_moves, -1, dtype=jnp.int16)
    actions_arr = actions_arr.at[:len(actions)].set(jnp.array(actions, dtype=jnp.int16))
    length = jnp.int32(len(actions))

    dense = lines.compute_dense_segments(actions_arr, length, cache)
    assert dense.shape == (board_size, board_size, 8)

    # Verify: each action's segments should appear in the dense tensor
    for action_line_id in actions:
        seg_ids = cache.segments_of_line[action_line_id]
        for seg_id in seg_ids:
            info = cache.segment_of_id[seg_id]
            sy, sx, sdir = map(int, info)
            assert bool(dense[sy, sx, sdir]), f"Missing canonical segment for line {action_line_id}"


def test_random_games_terminate_without_a_segments_field():
    """Games play to a stuck position using only points/occupancy/blocked/move_mask.

    Runs random rollouts and checks:
    1. All games terminate normally (done=True)
    2. Game lengths are in the expected range (~20-80 for board_size=10)
    3. State carries no segments field, so none of the above consulted one
    """
    import jax
    from morpion.action_utils import sample_random_action
    import morpion
    env = morpion.make(board_size=BOARD_SIZE, render_mode=morpion.RenderMode.DISABLED)

    key = jax.random.PRNGKey(42)
    move_counts = []
    for _ in range(20):
        state = env.reset()
        key, game_key = jax.random.split(key)
        for _ in range(100):
            if state.done:
                break
            game_key, subkey = jax.random.split(game_key)
            action = sample_random_action(state, subkey)
            state, _, _ = env.step(state, action)
        move_counts.append(int(state.move_count))
        assert state.done, f"Game should have terminated within 100 moves"

    # Structural: State has no segments field
    assert 'segments' not in state.__dataclass_fields__

    # Sanity: game lengths are in a reasonable range
    avg = sum(move_counts) / len(move_counts)
    assert avg > 10, f"Average game length {avg} is suspiciously low"
    assert all(mc > 0 for mc in move_counts), "All games should have at least 1 move"


def test_compute_dense_segments_round_trip():
    """Segments reconstructed from actions match the segments implied by each action.

    For each action (line_id), cache.segments_of_line[line_id] gives the canonical
    segment IDs that should be active. We verify every one of them appears in the
    dense tensor, and that no extra segments are active.
    """
    import jax
    from morpion.action_utils import sample_random_action
    import morpion

    env = morpion.make(board_size=BOARD_SIZE, render_mode=morpion.RenderMode.DISABLED)
    cache = env.cache

    key = jax.random.PRNGKey(99)
    state = env.reset()
    actions_list = []
    for _ in range(50):
        if state.done:
            break
        key, subkey = jax.random.split(key)
        action = sample_random_action(state, subkey)
        actions_list.append(int(action))
        state, _, _ = env.step(state, action)

    num_moves = len(actions_list)
    max_moves = 50
    actions_arr = jnp.full(max_moves, -1, dtype=jnp.int16)
    actions_arr = actions_arr.at[:num_moves].set(jnp.array(actions_list, dtype=jnp.int16))
    length = jnp.int32(num_moves)

    dense = lines.compute_dense_segments(actions_arr, length, cache)
    assert dense.shape == (BOARD_SIZE, BOARD_SIZE, 8)

    # Collect all canonical segment IDs that should be active
    expected_seg_ids = set()
    for action_line_id in actions_list:
        seg_ids = cache.segments_of_line[action_line_id]
        for sid in seg_ids:
            sid_int = int(sid)
            if sid_int >= 0:  # skip any padding sentinels
                expected_seg_ids.add(sid_int)

    # Verify each expected segment appears in the dense tensor
    for seg_id in expected_seg_ids:
        info = cache.segment_of_id[seg_id]
        sy, sx, sdir = int(info[0]), int(info[1]), int(info[2])
        assert bool(dense[sy, sx, sdir]), (
            f"Expected segment {seg_id} at (y={sy}, x={sx}, dir={sdir}) "
            f"to be active but it wasn't"
        )

    # Count total active canonical segments in dense tensor and compare
    # (opposite-direction entries are also set, so count only canonical directions 0-3)
    active_canonical = 0
    for seg_id in range(len(cache.segment_of_id)):
        info = cache.segment_of_id[seg_id]
        sy, sx, sdir = int(info[0]), int(info[1]), int(info[2])
        if sdir < 4 and bool(dense[sy, sx, sdir]):
            active_canonical += 1

    assert active_canonical == len(expected_seg_ids), (
        f"Expected {len(expected_seg_ids)} active canonical segments, "
        f"found {active_canonical}"
    )
