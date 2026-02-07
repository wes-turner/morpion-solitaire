"""Structured cache construction for Morpion geometry.

The Morpion environment indexes every canonical line, point, and directed segment with compact
integer IDs so JAX kernels can update state with simple scatter operations. This module builds those
lookup tables once per environment and exposes them through the `StructuredCache` dataclass.

Canonical line indexing uses the following conventions:

- `LineId` is an integer in `[0, num_lines)` that refers to a canonical line described by
  `(y, x, direction)` with `(y, x)` the anchor cell (row, column) and `direction` one of the four
  forward directions (up, up-right, right, down-right).
- `PointId` is an integer in `[0, board_size * board_size)` computed as `y * board_size + x` in
  row-major order.
- `SegmentId` is an integer in `[0, num_points * 4)` that flattens a point together with a canonical
  direction. Only the subset that stays on the board is used; `valid_segment_ids` enumerates them.
"""

import collections
from typing import TYPE_CHECKING, Tuple

import jax.numpy as jnp
import numpy as np

from morpion.types import (CANONICAL_DIRECTION_COUNT,
                           CANONICAL_DIR_VEC,
                           COORD_COMPONENT_DTYPE,
                           DIR_COMPONENT_DTYPE,
                           LINE_ID_DTYPE,
                           OPPOSITE_DIRECTION_OFFSET,
                           POINT_ID_DTYPE,
                           SEGMENT_ID_DTYPE)

if TYPE_CHECKING:
    from dataclasses import dataclass
else:
    from chex import dataclass

CANONICAL_DIR_VEC_NP = np.asarray(CANONICAL_DIR_VEC, dtype=np.int32)


@dataclass
class StructuredCache:
    """Lookup tables that define Morpion board topology.

    board_size
        Board dimension in cells.
    line_length
        Canonical line length used to enumerate LineIds.
    num_points
        Total number of PointIds (`board_size * board_size`).
    num_lines
        Total number of canonical lines retained in the index.
    num_segments
        Total number of canonical segments (`num_points * 4`).
    max_point_lines
        Maximum number of canonical lines that touch any single point.
    max_blockers
        Maximum number of blocking lines any line can have.
    line_of_id
        Array with shape `(num_lines, 3)` translating a LineId back to `(y, x, direction)`.
    id_of_line
        Array with shape `(board_size, board_size, 4)` translating a canonical descriptor to a
        LineId (`-1` if the line leaves the board).
    segment_of_id
        Array with shape `(num_segments, 3)` translating SegmentIds back to `(y, x, direction)`.
    valid_segment_ids
        One-dimensional array containing only the SegmentIds whose target cell lies on the board.
    points_of_line
        Array with shape `(num_lines, line_length)` containing the point IDs touched by each
        canonical line.
    segments_of_line
        Array with shape `(num_lines, line_length - 1)` listing the canonical segment IDs activated
        when the line is drawn.
    lines_of_point
        Array with shape `(num_points, max_point_lines)` listing the LineIds that include each
        point. Padded with `-1` beyond the true degree.
    blockers_of_line
        Array with shape `(num_lines, max_blockers)` listing LineIds whose segments overlap the
        referenced line. Padded with `-1` when fewer blockers exist.
    """

    board_size: int
    line_length: int
    num_points: int
    num_lines: int
    num_segments: int
    max_point_lines: int
    max_blockers: int
    line_of_id: jnp.ndarray
    id_of_line: jnp.ndarray
    segment_of_id: jnp.ndarray
    valid_segment_ids: jnp.ndarray
    points_of_line: jnp.ndarray
    segments_of_line: jnp.ndarray
    lines_of_point: jnp.ndarray
    blockers_of_line: jnp.ndarray


def build_cache(board_size: int, line_length: int) -> StructuredCache:
    """Construct geometry lookup tables for a given board size.

    Args:
        board_size: Number of rows/columns on the square board.
        line_length: Number of points that form a legal line for scoring.

    Returns:
        StructuredCache populated with canonical line descriptors and the
        precomputed translation tables required by the flattened state.
    """

    num_points = board_size * board_size
    line_of_id = _enumerate_canonical_lines(board_size, line_length)
    num_lines = line_of_id.shape[0]
    num_segments = num_points * CANONICAL_DIRECTION_COUNT

    id_of_line = _build_id_of_line(line_of_id, board_size)
    segment_of_id = _build_segment_descriptors(board_size)
    valid_segment_ids = _enumerate_valid_segment_ids(segment_of_id, board_size)

    points_of_line = _build_points_of_line(line_of_id, board_size, line_length)
    segments_of_line = _build_segments_of_line(points_of_line, line_of_id)
    lines_of_point = _build_lines_of_point(points_of_line, num_points)
    blockers_of_line = _build_blockers_of_line(segments_of_line, num_lines)

    max_point_lines = lines_of_point.shape[1]
    max_blockers = blockers_of_line.shape[1]

    return StructuredCache(
        board_size=board_size,
        line_length=line_length,
        num_points=num_points,
        num_lines=num_lines,
        num_segments=num_segments,
        max_point_lines=max_point_lines,
        max_blockers=max_blockers,
        line_of_id=jnp.asarray(line_of_id, dtype=COORD_COMPONENT_DTYPE),
        id_of_line=jnp.asarray(id_of_line, dtype=LINE_ID_DTYPE),
        points_of_line=jnp.asarray(points_of_line, dtype=POINT_ID_DTYPE),
        segments_of_line=jnp.asarray(segments_of_line, dtype=SEGMENT_ID_DTYPE),
        lines_of_point=jnp.asarray(lines_of_point, dtype=LINE_ID_DTYPE),
        blockers_of_line=jnp.asarray(blockers_of_line, dtype=LINE_ID_DTYPE),
        segment_of_id=jnp.asarray(segment_of_id, dtype=COORD_COMPONENT_DTYPE),
        valid_segment_ids=jnp.asarray(valid_segment_ids, dtype=SEGMENT_ID_DTYPE),
    )


def _enumerate_canonical_lines(board_size: int, line_length: int) -> np.ndarray:
    """Return all canonical line descriptors that remain on the board.

    Args:
        board_size: Number of rows/columns on the square board.
        line_length: Length of each canonical line in points.

    Returns:
        NumPy array shaped `(num_lines, 3)` where each row contains
        `(y, x, direction)` for a canonical line that fits entirely on the
        board.
    """
    limit = line_length - 1
    descriptors = []
    for direction, (dx, dy) in enumerate(CANONICAL_DIR_VEC_NP):
        for y in range(board_size):
            for x in range(board_size):
                end_x = x + limit * dx
                end_y = y + limit * dy
                if 0 <= end_x < board_size and 0 <= end_y < board_size:
                    descriptors.append((y, x, direction))
    return np.asarray(descriptors, dtype=COORD_COMPONENT_DTYPE)


def _build_id_of_line(line_of_id: np.ndarray, board_size: int) -> np.ndarray:
    """Create dense table translating canonical descriptors into line ids.

    Args:
        line_of_id: Array of `(y, x, direction)` canonical descriptors.
        board_size: Number of rows/columns on the board.

    Returns:
        Array shaped `(board_size, board_size, 4)` mapping canonical descriptors to the
        corresponding `LineId` (or `-1` if the line leaves the board).
    """
    table = np.full((board_size, board_size, CANONICAL_DIRECTION_COUNT), -1, dtype=LINE_ID_DTYPE)
    for line_id, (y, x, direction) in enumerate(line_of_id):
        table[y, x, direction] = line_id
    return table


def _build_points_of_line(line_of_id: np.ndarray, board_size: int, line_length: int) -> np.ndarray:
    """Construct flattened point ids for every canonical line.

    Args:
        line_of_id: Array of `(y, x, direction)` triples describing each canonical line.
        board_size: Number of rows/columns on the board.
        line_length: Number of points in each canonical line.

    Returns:
        Array shaped `(num_lines, line_length)` with row-major point ids for each canonical line.
    """
    points = np.zeros((line_of_id.shape[0], line_length), dtype=POINT_ID_DTYPE)
    for idx, (y, x, direction) in enumerate(line_of_id):
        dx, dy = CANONICAL_DIR_VEC_NP[direction]
        for step in range(line_length):
            px = x + step * dx
            py = y + step * dy
            points[idx, step] = py * board_size + px
    return points


def _build_segments_of_line(points_of_line: np.ndarray, line_of_id: np.ndarray) -> np.ndarray:
    """Map each line to the canonical segment ids it activates.

    Args:
        points_of_line: Array of point ids per line as returned by `_build_points_of_line`.
        line_of_id: Array of `(y, x, direction)` canonical line descriptors.

    Returns:
        Array shaped `(num_lines, line_length - 1)` containing flattened segment ids activated when
        the line is drawn.
    """
    line_dirs = line_of_id[:, 2].astype(np.int32)
    base = points_of_line[:, :-1].astype(np.int32) * CANONICAL_DIRECTION_COUNT
    segments = base + line_dirs[:, None]
    return segments.astype(SEGMENT_ID_DTYPE)


def _build_lines_of_point(points_of_line: np.ndarray, num_points: int) -> np.ndarray:
    """Build a padded lookup of line memberships for every point.

    Args:
        points_of_line: Array of point ids per canonical line.
        num_points: Total number of flattened board points.

    Returns:
        Array shaped `(num_points, max_point_lines)` listing the LineIds incident to each PointId,
        padded with `-1` beyond the true degree.
    """
    accumulator: list[list[int]] = [[] for _ in range(num_points)]
    for line_id, point_ids in enumerate(points_of_line):
        for point_id in point_ids:
            accumulator[point_id].append(line_id)

    max_point_lines = max((len(entries) for entries in accumulator), default=0)
    table = np.full((num_points, max_point_lines), -1, dtype=LINE_ID_DTYPE)
    for point_id, entries in enumerate(accumulator):
        indices = np.asarray(entries, dtype=LINE_ID_DTYPE)
        table[point_id, :indices.size] = indices
    return table


def _build_blockers_of_line(segments_of_line: np.ndarray, num_lines: int) -> np.ndarray:
    """Precompute which lines block each other via overlapping segments.

    Args:
        segments_of_line: Array of canonical segment ids per line.
        num_lines: Total number of canonical lines.

    Returns:
        Array of shape `(num_lines, max_blockers)` listing the blocking LineIds for each line.
        Entries beyond the real blocker count are padded with `-1`.
    """
    segment_to_lines: collections.defaultdict[int, list[int]] = collections.defaultdict(list)
    for line_id, segment_ids in enumerate(segments_of_line):
        for segment_id in segment_ids:
            segment_to_lines[int(segment_id)].append(line_id)

    blockers: list[set[int]] = [set() for _ in range(num_lines)]
    for line_ids in segment_to_lines.values():
        if len(line_ids) <= 1:
            continue
        for source in line_ids:
            blockers[source].update(target for target in line_ids if target != source)

    max_blockers = max((len(entries) for entries in blockers), default=0)
    table = np.full((num_lines, max_blockers), -1, dtype=LINE_ID_DTYPE)
    for line_id, entries in enumerate(blockers):
        targets = np.asarray(sorted(entries), dtype=LINE_ID_DTYPE)
        table[line_id, :targets.size] = targets
    return table


def _build_segment_descriptors(board_size: int) -> np.ndarray:
    """Create `(y, x, direction)` descriptors for every canonical segment.

    Args:
        board_size: Number of rows/columns on the board.

    Returns:
        Array shaped `(num_segments, 3)` containing `(y, x, direction)` descriptors for all
        canonical segments (including those that leave the board).
    """
    num_points = board_size * board_size
    num_segments = num_points * CANONICAL_DIRECTION_COUNT
    coords = np.zeros((num_segments, 2), dtype=COORD_COMPONENT_DTYPE)
    directions = np.zeros((num_segments,), dtype=DIR_COMPONENT_DTYPE)

    for point_id in range(num_points):
        y = point_id // board_size
        x = point_id % board_size
        base_segment = point_id * CANONICAL_DIRECTION_COUNT
        for direction in range(CANONICAL_DIRECTION_COUNT):
            segment_id = base_segment + direction
            coords[segment_id] = (y, x)
            directions[segment_id] = direction

    return np.column_stack((coords, directions))


def _enumerate_valid_segment_ids(segment_of_id: np.ndarray, board_size: int) -> np.ndarray:
    """Identify canonical segments whose targets remain on the board.

    Args:
        segment_of_id: `(num_segments, 3)` array describing segment origins and directions.
        board_size: Number of rows/columns on the board.

    Returns:
        One-dimensional array of SegmentId values whose target endpoint lies on the board.
    """
    origins = segment_of_id[:, :2].astype(np.int16)
    directions = segment_of_id[:, 2].astype(np.int16)
    dir_vec = CANONICAL_DIR_VEC_NP[directions]
    nx = origins[:, 1] + dir_vec[:, 0]
    ny = origins[:, 0] + dir_vec[:, 1]
    mask = ((nx >= 0) & (nx < board_size) & (ny >= 0) & (ny < board_size))
    return np.nonzero(mask)[0].astype(SEGMENT_ID_DTYPE)


__all__ = [
    "StructuredCache",
    "build_cache",
    "CANONICAL_DIRECTION_COUNT",
    "CANONICAL_DIR_VEC",
    "OPPOSITE_DIRECTION_OFFSET",
]
