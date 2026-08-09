"""Check generated games against an independent implementation of the 5T rules.

The helpers below deliberately reimplement Morpion 5T from scratch: plain
Python, no import from `morpion`, no shared geometry. Two independent
implementations agreeing is the point -- a bug in `morpion/lines.py` cannot
hide here, because nothing here calls it.

The one thing the two do share is the LineId convention, so
`test_line_table_matches_cache_ordering` pins that first. If the cache's
enumeration order ever drifts, every `tbl[lid]` decode below silently
becomes wrong, and these tests would report nonsense rather than fail
honestly.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest

import morpion
from morpion.rendering import RenderMode
from nrpa.search import LevelSpec, build_search

BOARD_SIZE = 23
ALPHA = 1.0
MAX_MOVES = 180
PAD = 16
SEEDS = (0, 1, 2)

DIRS = [(0, -1), (1, -1), (1, 0), (1, 1)]  # up, up-right, right, down-right
L = 5
INITIAL_PT_OFFSETS = (
    (3, 0), (4, 0), (5, 0), (6, 0), (3, 1), (6, 1), (3, 2), (6, 2), (0, 3),
    (1, 3), (2, 3), (3, 3), (6, 3), (7, 3), (8, 3), (9, 3), (0, 4), (9, 4),
    (0, 5), (9, 5), (0, 6), (1, 6), (2, 6), (3, 6), (6, 6), (7, 6), (8, 6),
    (9, 6), (3, 7), (6, 7), (3, 8), (6, 8), (3, 9), (4, 9), (5, 9), (6, 9),
)


def line_table(bs):
    """(y,x,dir) canonical lines fully on a bs x bs board, in cache order."""
    out = []
    for d, (dx, dy) in enumerate(DIRS):
        for y in range(bs):
            for x in range(bs):
                if 0 <= x + (L - 1) * dx < bs and 0 <= y + (L - 1) * dy < bs:
                    out.append((y, x, d))
    return out


def pts_of(y, x, d):
    dx, dy = DIRS[d]
    return [(x + s * dx, y + s * dy) for s in range(L)]


def start_set(bs):
    ind = (bs - 9) // 2
    return {(ox + ind, oy + ind) for ox, oy in INITIAL_PT_OFFSETS}


def legal_moves(occupied, used_segs, lo, hi):
    """Count legal 5T moves with all 5 points inside [lo,hi] in x and y."""
    n = 0
    examples = []
    for d, (dx, dy) in enumerate(DIRS):
        for y in range(lo, hi + 1):
            for x in range(lo, hi + 1):
                ex, ey = x + (L - 1) * dx, y + (L - 1) * dy
                if not (lo <= ex <= hi and lo <= ey <= hi):
                    continue
                pts = [(x + s * dx, y + s * dy) for s in range(L)]
                filled = sum(1 for p in pts if p in occupied)
                if filled != L - 1:
                    continue
                sg = [(pts[i], pts[i + 1]) for i in range(L - 1)]
                if any(s in used_segs for s in sg):
                    continue
                n += 1
                if len(examples) < 3:
                    examples.append((x, y, d))
    return n, examples


class Replay(NamedTuple):
    """What replaying one game through the independent rules produced."""
    length: int
    hole_errs: int   # played lines that did not have exactly one empty point
    seg_errs: int    # played lines reusing a segment of an earlier line
    margin: int      # cells between the occupied bounding box and the board edge
    real_n: int      # legal moves remaining within the real board
    big_n: int       # legal moves remaining on a board padded by PAD


def _replay(actions, bs, tbl):
    """Replay a line-id sequence under the independent 5T rules."""
    occupied = set(start_set(bs))
    used = set()
    hole_errs = 0
    seg_errs = 0
    for lid in actions:
        y, x, d = tbl[lid]
        pts = pts_of(y, x, d)
        holes = [p for p in pts if p not in occupied]
        if len(holes) != 1:
            hole_errs += 1
        sg = [(pts[i], pts[i + 1]) for i in range(L - 1)]
        if any(s in used for s in sg):
            seg_errs += 1
        used.update(sg)
        if holes:
            occupied.add(holes[0])

    xs = [p[0] for p in occupied]
    ys = [p[1] for p in occupied]
    margin = min(min(xs), min(ys), bs - 1 - max(xs), bs - 1 - max(ys))

    real_n, _ = legal_moves(occupied, used, 0, bs - 1)
    big_n, _ = legal_moves(occupied, used, -PAD, bs - 1 + PAD)
    return Replay(len(actions), hole_errs, seg_errs, margin, real_n, big_n)


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=BOARD_SIZE, render_mode=RenderMode.DISABLED)


@pytest.fixture(scope="module")
def replays(env):
    """One completed game per seed, replayed through the 5T rules."""
    tbl = line_table(BOARD_SIZE)
    fn = build_search(env, [LevelSpec(iters=20, width=1)], ALPHA, MAX_MOVES)
    out = {}
    for seed in SEEDS:
        policy = jnp.zeros(env.cache.num_lines, dtype=jnp.float32)
        actions, length, _score, _pol = fn(policy, jax.random.PRNGKey(seed))
        acts = [int(a) for a in actions[:int(length)]]
        out[seed] = _replay(acts, BOARD_SIZE, tbl)
    return out


class TestIndependent5TValidatorE2E:

    def test_line_table_matches_cache_ordering(self, env):
        """The validator's independent line enumeration must agree with the
        cache's LineId ordering, or every decode below is meaningless."""
        bs = env.config.board_size
        # .tolist() in one transfer; per-element int() would be ~5k device syncs.
        assert [tuple(row) for row in env.cache.line_of_id.tolist()] == line_table(bs)

    @pytest.mark.parametrize("seed", SEEDS)
    def test_every_played_line_had_exactly_one_empty_point(self, replays, seed):
        assert replays[seed].hole_errs == 0

    @pytest.mark.parametrize("seed", SEEDS)
    def test_no_two_played_lines_share_a_segment(self, replays, seed):
        """The 5T rule: lines may touch at endpoints but not overlap."""
        assert replays[seed].seg_errs == 0

    @pytest.mark.parametrize("seed", SEEDS)
    def test_game_ends_with_no_legal_move_remaining(self, replays, seed):
        assert replays[seed].real_n == 0

    @pytest.mark.parametrize("seed", SEEDS)
    def test_game_is_not_truncated_by_the_board_bound(self, replays, seed):
        """Termination is a property of the position, not of the board size:
        no legal move exists even on a board padded PAD cells in every
        direction. If this fails, the board is too small for the config and
        the games are ending early."""
        assert replays[seed].big_n == 0
