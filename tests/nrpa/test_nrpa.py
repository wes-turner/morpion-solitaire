"""Tests for nrpa.search (recursive NRPA builder)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import morpion
from morpion.rendering import RenderMode

from nrpa.adapt import (
    adapt_replay,
    batch_policy_gradient,
    generalized_gradient_replay,
    softmax_policy_gradient,
)
from nrpa.search import LevelSpec, build_search
from nrpa.trajectory import rollout_without_masks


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


class TestLevelSpec:

    def test_defaults(self):
        spec = LevelSpec(iters=20, width=10)
        assert spec.adapt == "best"
        assert spec.gamma == 1.0
        assert spec.beta == 1.0

    def test_custom(self):
        spec = LevelSpec(iters=5, width=4, adapt="advantage", gamma=0.5, beta=2.0)
        assert spec.adapt == "advantage"
        assert spec.gamma == 0.5
        assert spec.beta == 2.0

    def test_frozen(self):
        spec = LevelSpec(iters=5, width=1)
        with pytest.raises(AttributeError):
            spec.iters = 10


class TestBuildSearchBaseCaseNoLevels:

    def test_single_rollout(self, env, num_lines):
        """build_search with no level specs performs a single rollout."""
        fn = build_search(env, [], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, evolved_pol = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0
        assert float(score) == float(length)
        # Base case returns input policy unchanged
        np.testing.assert_array_equal(evolved_pol, policy)

    def test_deterministic(self, env, num_lines):
        """Same seed produces identical results."""
        fn = build_search(env, [], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)

        a1, l1, s1, _ = fn(policy, jax.random.PRNGKey(42))
        a2, l2, s2, _ = fn(policy, jax.random.PRNGKey(42))

        assert int(l1) == int(l2)
        assert float(s1) == float(s2)
        np.testing.assert_array_equal(a1, a2)


class TestBuildSearchOneLevelSerial:

    def test_completes_and_improves(self, env, num_lines):
        """1-level with 5 iterations should produce a result."""
        fn = build_search(env, [_ls(5)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, evolved_pol = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0
        assert float(score) > 0
        # Evolved policy should differ from initial
        assert not jnp.allclose(evolved_pol, policy)

    def test_deterministic(self, env, num_lines):
        """Same seed produces identical results."""
        fn = build_search(env, [_ls(5)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)

        a1, l1, s1, _ = fn(policy, jax.random.PRNGKey(42))
        a2, l2, s2, _ = fn(policy, jax.random.PRNGKey(42))

        assert float(s1) == float(s2)
        assert int(l1) == int(l2)
        np.testing.assert_array_equal(a1, a2)


class TestBuildSearchTwoLevelsSerial:

    def test_completes(self, env, num_lines):
        """2-level serial search produces valid results."""
        fn = build_search(env, [_ls(3), _ls(2)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_deterministic(self, env, num_lines):
        fn = build_search(env, [_ls(3), _ls(2)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)

        _, _, s1, _ = fn(policy, jax.random.PRNGKey(42))
        _, _, s2, _ = fn(policy, jax.random.PRNGKey(42))

        assert float(s1) == float(s2)

    def test_different_seeds_differ(self, env, num_lines):
        fn = build_search(env, [_ls(3), _ls(2)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)

        a1, _, _, _ = fn(policy, jax.random.PRNGKey(0))
        a2, _, _, _ = fn(policy, jax.random.PRNGKey(999))

        assert not jnp.array_equal(a1, a2)


class TestBuildSearchWithWidth:

    def test_width_gt_1_completes(self, env, num_lines):
        """Width > 1 at inner level uses vmap and produces results."""
        fn = build_search(env, [_ls(3, 4), _ls(2)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_width_gt_1_deterministic(self, env, num_lines):
        fn = build_search(env, [_ls(3, 4), _ls(2)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)

        _, _, s1, _ = fn(policy, jax.random.PRNGKey(42))
        _, _, s2, _ = fn(policy, jax.random.PRNGKey(42))

        assert float(s1) == float(s2)

    def test_multi_level_width(self, env, num_lines):
        """Width > 1 at multiple levels."""
        fn = build_search(env, [_ls(2, 4), _ls(2, 2)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0


class TestJITCompilation:

    def test_jit_no_levels(self, env, num_lines):
        fn = jax.jit(build_search(env, [], ALPHA, MAX_MOVES))
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(0))
        assert int(length) > 0

    def test_jit_one_level(self, env, num_lines):
        fn = jax.jit(build_search(env, [_ls(3)], ALPHA, MAX_MOVES))
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(0))
        assert int(length) > 0

    def test_jit_two_levels_with_width(self, env, num_lines):
        fn = jax.jit(build_search(env, [_ls(2, 4), _ls(2)], ALPHA, MAX_MOVES))
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(0))
        assert int(length) > 0


class TestHigherNesting:

    def test_three_levels(self, env, num_lines):
        """L=3 with small iterations."""
        fn = build_search(env, [_ls(2), _ls(2), _ls(2)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0


class TestAdvantageSearch:

    def test_advantage_rollout_parent(self, env, num_lines):
        """Advantage at rollout parent (L1) uses stored masks."""
        specs = [_ls(3, 4, adapt="advantage")]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_advantage_non_rollout_parent(self, env, num_lines):
        """Advantage at L2+ uses generalized_gradient_replay."""
        specs = [_ls(2, 4, adapt="advantage"), _ls(2)]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_advantage_jit(self, env, num_lines):
        """Advantage search is JIT-compilable."""
        specs = [_ls(2, 4, adapt="advantage")]
        fn = jax.jit(build_search(env, specs, ALPHA, MAX_MOVES))
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_advantage_width1(self, env, num_lines):
        """Advantage with width=1 uses P+1=2 trajectories (current + best)."""
        specs = [_ls(3, 1, adapt="advantage")]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0


class TestSoftmaxSearch:

    def test_softmax_rollout_parent(self, env, num_lines):
        """Softmax at rollout parent with width > 1."""
        specs = [_ls(3, 4, adapt="softmax")]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_softmax_width1(self, env, num_lines):
        """Softmax with width=1 uses P+1=2 trajectories."""
        specs = [_ls(3, 1, adapt="softmax")]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_softmax_jit(self, env, num_lines):
        """Softmax search is JIT-compilable."""
        specs = [_ls(2, 4, adapt="softmax")]
        fn = jax.jit(build_search(env, specs, ALPHA, MAX_MOVES))
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_softmax_non_rollout_parent(self, env, num_lines):
        """Softmax at L2+."""
        specs = [_ls(2, 4, adapt="softmax"), _ls(2)]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0


class TestGammaSearch:

    def test_gamma_zero(self, env, num_lines):
        """gamma=0 (frozen gradient) completes."""
        specs = [_ls(3, adapt="best", gamma=0.0)]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_gamma_half(self, env, num_lines):
        """gamma=0.5 completes."""
        specs = [_ls(3, adapt="best", gamma=0.5)]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_gamma0_vs_gamma1_differ(self, env, num_lines):
        """gamma=0 and gamma=1 should produce different results."""
        specs_g0 = [_ls(3, adapt="best", gamma=0.0)]
        specs_g1 = [_ls(3, adapt="best", gamma=1.0)]
        fn_g0 = build_search(env, specs_g0, ALPHA, MAX_MOVES)
        fn_g1 = build_search(env, specs_g1, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        _, _, _, pol_g0 = fn_g0(policy, key)
        _, _, _, pol_g1 = fn_g1(policy, key)
        # Policies should differ (different gradient computation)
        assert not jnp.allclose(pol_g0, pol_g1)


class TestAdaptCombinations:
    """Test all adapt × width combinations."""

    @pytest.mark.parametrize("adapt_mode,width", [
        ("best", 1),
        ("best", 4),
        ("advantage", 4),
        ("softmax", 4),
        ("softmax", 1),
        ("advantage", 1),
    ])
    def test_combination(self, env, num_lines, adapt_mode, width):
        """Each adapt × width combination produces a valid result."""
        specs = [_ls(2, width, adapt=adapt_mode), _ls(2)]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0
        assert float(score) > 0


class TestMixedPerLevelConfigs:
    """Test configs where different levels use different strategies."""

    def test_advantage_l1_best_l2(self, env, num_lines):
        """advantage at L1 (rollout parent), best at L2."""
        specs = [
            _ls(3, 4, adapt="advantage"),  # L1: advantage with stored masks
            _ls(2),                         # L2: best (default)
        ]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_softmax_l1_advantage_l2(self, env, num_lines):
        """softmax at L1, advantage at L2."""
        specs = [
            _ls(2, 4, adapt="softmax"),     # L1: softmax
            _ls(2, 2, adapt="advantage"),    # L2: advantage
        ]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0

    def test_three_level_mixed(self, env, num_lines):
        """3 levels with different strategies at each."""
        specs = [
            _ls(2, 4, adapt="advantage"),           # L1: advantage
            _ls(2, 2, adapt="softmax", beta=2.0),   # L2: softmax
            _ls(2),                                   # L3: best (default)
        ]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        actions, length, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0


class TestSpecOrdering:
    """Regression tests locking in deterministic scores after spec ordering fix.

    With the fix, spec[0] is the rollout leaf and spec[-1] is the
    search root. Any future reversal will change the JIT tree structure and
    break these golden values.
    """

    def test_order_matters(self, env, num_lines):
        """[A, B] and [B, A] produce different scores."""
        specs_ab = [_ls(3, 4), _ls(2)]
        specs_ba = [_ls(2), _ls(3, 4)]
        fn_ab = build_search(env, specs_ab, ALPHA, MAX_MOVES)
        fn_ba = build_search(env, specs_ba, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        _, _, score_ab, _ = fn_ab(policy, key)
        _, _, score_ba, _ = fn_ba(policy, key)
        assert float(score_ab) != float(score_ba)

    def test_golden_score_2level(self, env, num_lines):
        """Lock in deterministic score for 2-level config."""
        fn = build_search(env, [_ls(3, 4), _ls(2)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        _, _, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert float(score) == 80.0

    def test_golden_score_3level(self, env, num_lines):
        """Lock in deterministic score for 3-level config."""
        fn = build_search(env, [_ls(2, 4), _ls(2, 2), _ls(2)], ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        _, _, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert float(score) == 72.0

    def test_spec0_advantage_is_rollout_parent(self, env, num_lines):
        """spec[0] with advantage+width>1 is rollout parent (uses fused gradient).

        With correct ordering, spec[0] is the rollout leaf -> rollout parent ->
        uses rollout_with_gradient for inline gradient computation.
        If ordering reverts, spec[0] becomes the search root -> NOT rollout
        parent -> different code path -> different score.

        This golden pins spec ordering, not gamma handling. It does run the
        advantage peel-off, but `_ls` leaves gamma at its default 1.0, which
        is the branch that calls adapt_replay() and is unaffected by how the
        peel-off treats gamma != 1. For that path see TestFusedGradientSearch.
        """
        specs = [_ls(3, 4, adapt="advantage"), _ls(2)]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        _, _, score, _ = fn(policy, jax.random.PRNGKey(42))
        assert float(score) == 80.0


class TestPerLevelAlpha:

    def test_levelspec_alpha_default(self):
        """LevelSpec.alpha defaults to None."""
        spec = LevelSpec(iters=5)
        assert spec.alpha is None

    def test_per_level_alpha_differs_from_global(self, env, num_lines):
        """Per-level alpha on spec[0] produces different result than global."""
        # Per-level: spec[0] gets alpha=2.0, spec[1] falls back to global 1.0
        specs_per = [_ls(3, alpha=2.0), _ls(2)]
        # Global: both levels use alpha=2.0
        specs_global = [_ls(3), _ls(2)]

        fn_per = build_search(env, specs_per, 1.0, MAX_MOVES)
        fn_global = build_search(env, specs_global, 2.0, MAX_MOVES)

        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        _, _, score_per, _ = fn_per(policy, key)
        _, _, score_global, _ = fn_global(policy, key)
        # Should differ because outer level alpha differs (1.0 vs 2.0)
        assert float(score_per) != float(score_global)

    def test_alpha_none_uses_global(self, env, num_lines):
        """alpha=None falls back to global alpha."""
        specs_none = [_ls(3), _ls(2)]  # alpha=None on both
        specs_explicit = [_ls(3, alpha=1.0), _ls(2, alpha=1.0)]

        fn_none = build_search(env, specs_none, 1.0, MAX_MOVES)
        fn_explicit = build_search(env, specs_explicit, 1.0, MAX_MOVES)

        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        _, _, score_none, _ = fn_none(policy, key)
        _, _, score_explicit, _ = fn_explicit(policy, key)
        assert float(score_none) == float(score_explicit)


def _manual_fused_replay(env, num_lines, adapt_mode, gamma, beta, iters,
                         width, key, peeloff_ignores_gamma=False):
    """Replay an advantage/softmax search by hand, iteration by iteration.

    Mirrors the peel-off structure in nrpa.search._build_level: iteration 0
    adapts toward its own best candidate, and iterations 1..iters-1 combine
    the P current-trajectory gradients with one gradient replayed from the
    *pre-update* best.

    peeloff_ignores_gamma=True reproduces the pre-fix behaviour, in which
    iteration 0 called adapt_replay() -- a gamma=1.0 update -- whatever the
    level's configured gamma was.

    Returns the evolved policy.
    """
    policy = jnp.zeros(num_lines, dtype=jnp.float32)
    k = key

    def rollouts(pol, sub_key):
        # width=1 takes the unbatched branch of _run_one_search, which passes
        # sub_key straight through instead of splitting it.
        keys = ([sub_key] if width == 1
                else list(jax.random.split(sub_key, width)))
        return [rollout_without_masks(env, kk, env.reset(), pol, MAX_MOVES)
                for kk in keys]

    # --- Iteration 0 (peel-off) ---
    k, sub_key = jax.random.split(k)
    trajs = rollouts(policy, sub_key)
    best_idx = int(jnp.argmax(jnp.array([t.score for t in trajs])))
    best_a = trajs[best_idx].actions
    best_l = trajs[best_idx].length
    best_s = trajs[best_idx].score

    if peeloff_ignores_gamma:
        policy = adapt_replay(policy, best_a, best_l, env, ALPHA, MAX_MOVES)
    else:
        policy = policy + generalized_gradient_replay(
            policy, best_a, best_l, env, ALPHA, MAX_MOVES, gamma)

    # --- Iterations 1..iters-1 (loop body) ---
    for _ in range(iters - 1):
        k, sub_key = jax.random.split(k)
        trajs = rollouts(policy, sub_key)
        cur_scores = jnp.array([t.score for t in trajs])
        cand_idx = int(jnp.argmax(cur_scores))

        # Gradients are taken against the best from BEFORE this update.
        old_a, old_l, old_s = best_a, best_l, best_s
        if float(cur_scores[cand_idx]) > float(best_s):
            best_a = trajs[cand_idx].actions
            best_l = trajs[cand_idx].length
            best_s = trajs[cand_idx].score

        cur_grads = jnp.stack([
            generalized_gradient_replay(policy, t.actions, t.length, env,
                                        ALPHA, MAX_MOVES, gamma)
            for t in trajs
        ])
        best_grad = generalized_gradient_replay(
            policy, old_a, old_l, env, ALPHA, MAX_MOVES, gamma)

        all_grads = jnp.concatenate([cur_grads, best_grad[None, :]], axis=0)
        all_scores = jnp.concatenate([cur_scores, jnp.reshape(old_s, (1,))])

        if adapt_mode == "advantage":
            policy = batch_policy_gradient(policy, all_grads, all_scores)
        else:
            policy = softmax_policy_gradient(policy, all_grads, all_scores,
                                             beta)

    return policy


class TestFusedGradientSearch:
    """Verify fused gradient (rollout_with_gradient) produces valid results."""

    @pytest.mark.parametrize("adapt_mode", ["advantage", "softmax"])
    @pytest.mark.parametrize("width", [1, 4])
    def test_fused_produces_valid_results(self, env, num_lines, adapt_mode,
                                          width):
        """build_search with advantage/softmax produces valid results."""
        gamma = 0.5
        specs = [_ls(3, width, adapt=adapt_mode, gamma=gamma)]

        fn = build_search(env, specs, ALPHA, MAX_MOVES)

        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)

        _, _, score, pol = fn(policy, key)

        assert float(score) > 0
        assert jnp.all(jnp.isfinite(pol))
        # The search adapted the policy rather than returning it untouched.
        assert not jnp.allclose(pol, policy)

        # gamma reaches the adaptation path at all. At iters=3 the loop body
        # alone is enough to separate these two runs, so this does not isolate
        # the peel-off -- test_peeloff_only_policy_tracks_gamma does that.
        fn_g1 = build_search(
            env, [_ls(3, width, adapt=adapt_mode, gamma=1.0)],
            ALPHA, MAX_MOVES,
        )
        _, _, _, pol_g1 = fn_g1(policy, key)
        assert not jnp.allclose(pol, pol_g1)

    @pytest.mark.parametrize("adapt_mode", ["advantage", "softmax"])
    def test_fused_nested(self, env, num_lines, adapt_mode):
        """Fused gradient works under 2-level nesting (only rollout parent fuses)."""
        specs = [_ls(2, 4, adapt=adapt_mode, gamma=0.5), _ls(2)]

        fn = build_search(env, specs, ALPHA, MAX_MOVES)

        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)

        _, _, score, pol = fn(policy, key)

        assert float(score) > 0
        assert jnp.all(jnp.isfinite(pol))
        assert not jnp.allclose(pol, policy)

    @pytest.mark.parametrize("adapt_mode", ["advantage", "softmax"])
    @pytest.mark.parametrize("width", [1, 4])
    def test_peeloff_only_policy_tracks_gamma(self, env, num_lines, adapt_mode,
                                              width):
        """iters=1 isolates the peel-off: distinct gammas, distinct policies.

        With iters=1 the fori_loop runs zero times, so the evolved policy is
        exactly the iteration-0 update. If that update ignores the configured
        gamma, all three runs collapse onto the gamma=1.0 result.
        """
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)

        pols = {}
        for gamma in (0.0, 0.5, 1.0):
            fn = build_search(
                env, [_ls(1, width, adapt=adapt_mode, gamma=gamma)],
                ALPHA, MAX_MOVES,
            )
            _, _, _, pols[gamma] = fn(policy, key)

        assert not jnp.allclose(pols[0.0], pols[1.0])
        assert not jnp.allclose(pols[0.5], pols[1.0])
        assert not jnp.allclose(pols[0.0], pols[0.5])

    @pytest.mark.parametrize("adapt_mode", ["advantage", "softmax"])
    @pytest.mark.parametrize("width", [1, 4])
    @pytest.mark.parametrize("gamma", [0.0, 0.5])
    def test_fused_gamma_matches_manual_replay(self, env, num_lines,
                                               adapt_mode, width, gamma):
        """Exact pin on the gamma != 1 path, peel-off included.

        The evolved policy must equal an independently computed replay in
        which iteration 0 applies the configured gamma. iters=2 keeps the
        comparison exact: only one loop-body iteration runs, so the
        float-ordering difference between the fused in-rollout gradient and
        generalized_gradient_replay cannot feed back into a later rollout's
        action sampling.
        """
        beta = 1.0
        specs = [_ls(2, width, adapt=adapt_mode, gamma=gamma, beta=beta)]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)

        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        _, _, _, pol_search = fn(policy, key)

        expected = _manual_fused_replay(
            env, num_lines, adapt_mode, gamma, beta, 2, width, key,
        )
        pre_fix = _manual_fused_replay(
            env, num_lines, adapt_mode, gamma, beta, 2, width, key,
            peeloff_ignores_gamma=True,
        )

        # Without this the assertion below could pass for a build that
        # ignores gamma in the peel-off.
        assert not jnp.allclose(expected, pre_fix), (
            "gamma made no difference to this trajectory — test is vacuous"
        )
        np.testing.assert_allclose(pol_search, expected, rtol=1e-5, atol=1e-5)


class TestPeelOffEdgeCases:
    """Edge-case tests for the peel-off iteration in advantage/softmax."""

    @pytest.mark.parametrize("adapt_mode", ["advantage", "softmax"])
    @pytest.mark.parametrize("width", [1, 4])
    def test_iters_1(self, env, num_lines, adapt_mode, width):
        """iters=1: fori_loop runs 0 times, peel-off handles everything."""
        specs = [_ls(1, width, adapt=adapt_mode)]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        _, length, score, pol = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0
        assert float(score) > 0
        assert jnp.all(jnp.isfinite(pol))
        # Policy should have been adapted (peel-off does adapt_replay)
        assert not jnp.allclose(pol, policy)

    @pytest.mark.parametrize("adapt_mode", ["advantage", "softmax"])
    def test_iters_2(self, env, num_lines, adapt_mode):
        """iters=2: peel-off + 1 loop iteration. Minimal non-trivial case."""
        specs = [_ls(2, 4, adapt=adapt_mode)]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy = jnp.zeros(num_lines, dtype=jnp.float32)
        _, length, score, pol = fn(policy, jax.random.PRNGKey(42))
        assert int(length) > 0
        assert jnp.all(jnp.isfinite(pol))


class TestManualReplay:
    """Semantic equivalence tests: verify search matches manual computation.

    These tests confirm that the peel-off approach correctly uses the
    PRIOR iteration's best trajectory in the P+1 gradient slot, not a
    duplicate of the current iteration's trajectory.
    """

    def test_advantage_manual_replay(self, env, num_lines):
        """Verify advantage search matches manual step-by-step computation.

        Manual replay for width=1, iters=2:
          iter 0 (peel-off): rollout -> T0, policy_1 = adapt_replay(policy_0, T0)
          iter 1 (loop body): rollout -> T1,
            current_grad = gradient_replay(policy_1, T1)
            best_grad = gradient_replay(policy_1, T0)  <- PRIOR best
            scores = [T1.score, T0.score]               <- PRIOR best score
            policy_2 = batch_policy_gradient(policy_1, [...], scores)
        """
        specs = [_ls(2, 1, adapt="advantage")]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy_0 = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)

        _, _, score_search, pol_search = fn(policy_0, key)

        # Manual replay: same key splits as the search function
        k = key
        # Iteration 0 (peel-off)
        k, sub_key_0 = jax.random.split(k)
        state_0 = env.reset()
        traj_0 = rollout_without_masks(env, sub_key_0, state_0, policy_0,
                                       MAX_MOVES)
        policy_1 = adapt_replay(policy_0, traj_0.actions, traj_0.length,
                                env, ALPHA, MAX_MOVES)

        # Iteration 1 (loop body)
        k, sub_key_1 = jax.random.split(k)
        state_1 = env.reset()
        traj_1 = rollout_without_masks(env, sub_key_1, state_1, policy_1,
                                       MAX_MOVES)

        # In the loop body, old_best is T0 (from before update)
        # T1 is the candidate; best updates if T1 > T0
        # But gradients use OLD best (T0)
        current_grad = generalized_gradient_replay(
            policy_1, traj_1.actions, traj_1.length, env, ALPHA, MAX_MOVES,
            1.0)
        best_grad = generalized_gradient_replay(
            policy_1, traj_0.actions, traj_0.length, env, ALPHA, MAX_MOVES,
            1.0)

        all_grads = jnp.stack([current_grad, best_grad])
        all_scores = jnp.array([traj_1.score, traj_0.score])
        policy_2 = batch_policy_gradient(policy_1, all_grads, all_scores)

        np.testing.assert_allclose(pol_search, policy_2, rtol=1e-5)

    def test_softmax_manual_replay(self, env, num_lines):
        """Verify softmax search matches manual step-by-step computation."""
        beta = 1.0
        specs = [_ls(2, 1, adapt="softmax", beta=beta)]
        fn = build_search(env, specs, ALPHA, MAX_MOVES)
        policy_0 = jnp.zeros(num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)

        _, _, score_search, pol_search = fn(policy_0, key)

        # Manual replay
        k = key
        # Iteration 0 (peel-off)
        k, sub_key_0 = jax.random.split(k)
        state_0 = env.reset()
        traj_0 = rollout_without_masks(env, sub_key_0, state_0, policy_0,
                                       MAX_MOVES)
        policy_1 = adapt_replay(policy_0, traj_0.actions, traj_0.length,
                                env, ALPHA, MAX_MOVES)

        # Iteration 1 (loop body)
        k, sub_key_1 = jax.random.split(k)
        state_1 = env.reset()
        traj_1 = rollout_without_masks(env, sub_key_1, state_1, policy_1,
                                       MAX_MOVES)

        current_grad = generalized_gradient_replay(
            policy_1, traj_1.actions, traj_1.length, env, ALPHA, MAX_MOVES,
            1.0)
        best_grad = generalized_gradient_replay(
            policy_1, traj_0.actions, traj_0.length, env, ALPHA, MAX_MOVES,
            1.0)

        all_grads = jnp.stack([current_grad, best_grad])
        all_scores = jnp.array([traj_1.score, traj_0.score])
        policy_2 = softmax_policy_gradient(policy_1, all_grads, all_scores,
                                           beta)

        np.testing.assert_allclose(pol_search, policy_2, rtol=1e-5)
