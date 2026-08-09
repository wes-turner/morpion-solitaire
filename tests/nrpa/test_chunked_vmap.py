"""Tests for chunked vmap (width splitting) in nrpa.search."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import morpion
from morpion.rendering import RenderMode

from nrpa.search import LevelSpec, build_search, largest_divisor, validate_chunk_size


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=RenderMode.DISABLED)


@pytest.fixture(scope="module")
def num_lines(env):
    return env.cache.num_lines


MAX_MOVES = 180
ALPHA = 1.0


def _ls(iters, width=1, **kw):
    """Helper to create a LevelSpec."""
    return LevelSpec(iters=iters, width=width, **kw)


class TestLargestDivisor:

    def test_exact_target(self):
        assert largest_divisor(100, 50) == 50

    def test_target_not_divisor(self):
        # Largest divisor of 100 that is <= 30 is 25
        assert largest_divisor(100, 30) == 25

    def test_target_one(self):
        assert largest_divisor(100, 1) == 1

    def test_target_equals_n(self):
        assert largest_divisor(100, 100) == 100

    def test_target_exceeds_n(self):
        assert largest_divisor(100, 200) == 100

    def test_prime_n(self):
        # 821 is prime, only divisors are 1 and 821
        assert largest_divisor(821, 100) == 1

    def test_prime_n_target_above(self):
        assert largest_divisor(821, 821) == 821


class TestValidateChunkSize:

    def test_valid_chunk_size(self):
        validate_chunk_size(LevelSpec(iters=10, width=100, chunk_size=50))

    def test_chunk_size_none(self):
        validate_chunk_size(LevelSpec(iters=10, width=100, chunk_size=None))

    def test_chunk_size_equals_width(self):
        validate_chunk_size(LevelSpec(iters=10, width=100, chunk_size=100))

    def test_chunk_size_one(self):
        validate_chunk_size(LevelSpec(iters=10, width=100, chunk_size=1))

    def test_chunk_size_zero(self):
        with pytest.raises(ValueError, match="chunk_size must be >= 1"):
            validate_chunk_size(LevelSpec(iters=10, width=100, chunk_size=0))

    def test_chunk_size_exceeds_width(self):
        with pytest.raises(ValueError, match="exceeds width"):
            validate_chunk_size(LevelSpec(iters=10, width=100, chunk_size=200))

    def test_chunk_size_not_divisor(self):
        with pytest.raises(ValueError, match="must be divisible"):
            validate_chunk_size(LevelSpec(iters=10, width=100, chunk_size=30))


class TestChunkSizeDefault:

    def test_chunk_size_default_none(self):
        assert LevelSpec(iters=5).chunk_size is None

    def test_chunk_size_explicit(self):
        assert LevelSpec(iters=5, chunk_size=4).chunk_size == 4


class TestChunkedVmapEquivalence:
    """Core semantic correctness: chunked must match unchunked."""

    def test_best_width4_chunk2(self, env, num_lines):
        specs_full = [_ls(3, 4), _ls(2)]
        specs_chunked = [_ls(3, 4, chunk_size=2), _ls(2)]
        fn_full = build_search(env, specs_full, ALPHA, MAX_MOVES)
        fn_chunked = build_search(env, specs_chunked, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        a_full, l_full, s_full, _ = fn_full(policy, key)
        a_chunked, l_chunked, s_chunked, _ = fn_chunked(policy, key)
        assert float(s_full) == float(s_chunked)
        assert int(l_full) == int(l_chunked)
        np.testing.assert_array_equal(a_full, a_chunked)

    def test_best_width4_chunk1(self, env, num_lines):
        specs_full = [_ls(3, 4), _ls(2)]
        specs_chunked = [_ls(3, 4, chunk_size=1), _ls(2)]
        fn_full = build_search(env, specs_full, ALPHA, MAX_MOVES)
        fn_chunked = build_search(env, specs_chunked, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        a_full, l_full, s_full, _ = fn_full(policy, key)
        a_chunked, l_chunked, s_chunked, _ = fn_chunked(policy, key)
        assert float(s_full) == float(s_chunked)
        assert int(l_full) == int(l_chunked)
        np.testing.assert_array_equal(a_full, a_chunked)

    def test_advantage_width4_chunk2(self, env, num_lines):
        specs_full = [_ls(3, 4, adapt="advantage"), _ls(2)]
        specs_chunked = [_ls(3, 4, adapt="advantage", chunk_size=2), _ls(2)]
        fn_full = build_search(env, specs_full, ALPHA, MAX_MOVES)
        fn_chunked = build_search(env, specs_chunked, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        a_full, l_full, s_full, _ = fn_full(policy, key)
        a_chunked, l_chunked, s_chunked, _ = fn_chunked(policy, key)
        assert float(s_full) == float(s_chunked)
        assert int(l_full) == int(l_chunked)
        np.testing.assert_array_equal(a_full, a_chunked)

    def test_softmax_width4_chunk2(self, env, num_lines):
        specs_full = [_ls(3, 4, adapt="softmax"), _ls(2)]
        specs_chunked = [_ls(3, 4, adapt="softmax", chunk_size=2), _ls(2)]
        fn_full = build_search(env, specs_full, ALPHA, MAX_MOVES)
        fn_chunked = build_search(env, specs_chunked, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        a_full, l_full, s_full, _ = fn_full(policy, key)
        a_chunked, l_chunked, s_chunked, _ = fn_chunked(policy, key)
        assert float(s_full) == float(s_chunked)
        assert int(l_full) == int(l_chunked)
        np.testing.assert_array_equal(a_full, a_chunked)

    def test_advantage_width1_chunk1(self, env, num_lines):
        """Degenerate case: width=1 + chunk_size=1."""
        specs_full = [_ls(3, 1, adapt="advantage"), _ls(2)]
        specs_chunked = [_ls(3, 1, adapt="advantage", chunk_size=1), _ls(2)]
        fn_full = build_search(env, specs_full, ALPHA, MAX_MOVES)
        fn_chunked = build_search(env, specs_chunked, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        _, _, s_full, _ = fn_full(policy, key)
        _, _, s_chunked, _ = fn_chunked(policy, key)
        assert float(s_full) == float(s_chunked)

    def test_multi_level_width_inner_chunked(self, env, num_lines):
        """Chunk only the innermost level in a 3-level config."""
        specs_full = [_ls(2, 4), _ls(2, 2), _ls(2)]
        specs_chunked = [_ls(2, 4, chunk_size=2), _ls(2, 2), _ls(2)]
        fn_full = build_search(env, specs_full, ALPHA, MAX_MOVES)
        fn_chunked = build_search(env, specs_chunked, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        a_full, l_full, s_full, _ = fn_full(policy, key)
        a_chunked, l_chunked, s_chunked, _ = fn_chunked(policy, key)
        assert float(s_full) == float(s_chunked)
        assert int(l_full) == int(l_chunked)
        np.testing.assert_array_equal(a_full, a_chunked)


class TestChunkedVmapFusedGradient:
    """Block E compatibility: fused gradient with chunking."""

    def test_fused_advantage_chunked(self, env, num_lines):
        specs_full = [_ls(3, 4, adapt="advantage", gamma=0.5)]
        specs_chunked = [_ls(3, 4, adapt="advantage", gamma=0.5, chunk_size=2)]
        fn_full = build_search(env, specs_full, ALPHA, MAX_MOVES)
        fn_chunked = build_search(env, specs_chunked, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        _, _, s_full, _ = fn_full(policy, key)
        _, _, s_chunked, _ = fn_chunked(policy, key)
        assert float(s_full) == float(s_chunked)

    def test_fused_softmax_chunked(self, env, num_lines):
        specs_full = [_ls(3, 4, adapt="softmax", gamma=0.5)]
        specs_chunked = [_ls(3, 4, adapt="softmax", gamma=0.5, chunk_size=2)]
        fn_full = build_search(env, specs_full, ALPHA, MAX_MOVES)
        fn_chunked = build_search(env, specs_chunked, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        _, _, s_full, _ = fn_full(policy, key)
        _, _, s_chunked, _ = fn_chunked(policy, key)
        assert float(s_full) == float(s_chunked)

    def test_fused_nested_chunked(self, env, num_lines):
        specs_full = [_ls(2, 4, adapt="advantage", gamma=0.5), _ls(2)]
        specs_chunked = [_ls(2, 4, adapt="advantage", gamma=0.5, chunk_size=2),
                         _ls(2)]
        fn_full = build_search(env, specs_full, ALPHA, MAX_MOVES)
        fn_chunked = build_search(env, specs_chunked, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        _, _, s_full, _ = fn_full(policy, key)
        _, _, s_chunked, _ = fn_chunked(policy, key)
        assert float(s_full) == float(s_chunked)


class TestChunkedVmapGamma:
    """Chunking with non-default gamma."""

    def test_gamma_zero_chunked(self, env, num_lines):
        specs_full = [_ls(3, 4, gamma=0.0), _ls(2)]
        specs_chunked = [_ls(3, 4, gamma=0.0, chunk_size=2), _ls(2)]
        fn_full = build_search(env, specs_full, ALPHA, MAX_MOVES)
        fn_chunked = build_search(env, specs_chunked, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        a_full, l_full, s_full, _ = fn_full(policy, key)
        a_chunked, l_chunked, s_chunked, _ = fn_chunked(policy, key)
        assert float(s_full) == float(s_chunked)
        assert int(l_full) == int(l_chunked)
        np.testing.assert_array_equal(a_full, a_chunked)

    def test_gamma_half_chunked(self, env, num_lines):
        specs_full = [_ls(3, 4, gamma=0.5), _ls(2)]
        specs_chunked = [_ls(3, 4, gamma=0.5, chunk_size=2), _ls(2)]
        fn_full = build_search(env, specs_full, ALPHA, MAX_MOVES)
        fn_chunked = build_search(env, specs_chunked, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        a_full, l_full, s_full, _ = fn_full(policy, key)
        a_chunked, l_chunked, s_chunked, _ = fn_chunked(policy, key)
        assert float(s_full) == float(s_chunked)
        assert int(l_full) == int(l_chunked)
        np.testing.assert_array_equal(a_full, a_chunked)


class TestChunkedVmapJIT:

    def test_jit_compiles(self, env, num_lines):
        fn = jax.jit(build_search(
            env, [_ls(2, 4, chunk_size=2), _ls(2)], ALPHA, MAX_MOVES
        ))
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(0))
        assert int(length) > 0

    def test_jit_deterministic(self, env, num_lines):
        fn = jax.jit(build_search(
            env, [_ls(2, 4, chunk_size=2), _ls(2)], ALPHA, MAX_MOVES
        ))
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        _, _, s1, _ = fn(policy, key)
        _, _, s2, _ = fn(policy, key)
        assert float(s1) == float(s2)


class TestChunkedVmapGoldenScores:
    """Regression: chunked must match existing golden scores."""

    def test_golden_2level_chunked(self, env, num_lines):
        fn = build_search(env, [_ls(3, 4, chunk_size=2), _ls(2)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        _, _, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert float(score) == 80.0

    def test_golden_3level_inner_chunked(self, env, num_lines):
        fn = build_search(
            env,
            [_ls(2, 4, chunk_size=2), _ls(2, 2), _ls(2)],
            ALPHA, MAX_MOVES,
        )
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        _, _, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert float(score) == 72.0


class TestChunkSizeEqualsWidth:

    def test_chunk_equals_width_same_as_unchunked(self, env, num_lines):
        """chunk_size=width should produce exact same result as chunk_size=None."""
        specs_none = [_ls(3, 4), _ls(2)]
        specs_eq = [_ls(3, 4, chunk_size=4), _ls(2)]
        fn_none = build_search(env, specs_none, ALPHA, MAX_MOVES)
        fn_eq = build_search(env, specs_eq, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        a_none, l_none, s_none, _ = fn_none(policy, key)
        a_eq, l_eq, s_eq, _ = fn_eq(policy, key)
        assert float(s_none) == float(s_eq)
        assert int(l_none) == int(l_eq)
        np.testing.assert_array_equal(a_none, a_eq)
