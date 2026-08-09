"""E2E tests for NRPA orchestrator: integration tests for run_levels()."""

import json

import pytest

import jax
import morpion
from nrpa.orchestrator import run_levels
from nrpa.search import LevelSpec


@pytest.fixture(scope="module")
def env():
    return morpion.make(board_size=23, render_mode=morpion.RenderMode.DISABLED)


MAX_MOVES = 180


def _ls(iters, width=1, **kw):
    return LevelSpec(iters=iters, width=width, **kw)


class TestRunLevels:

    def test_basic_serial(self, env):
        traj = run_levels(
            level_specs=[_ls(5), _ls(3)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0
        assert int(traj.length) > 0

    def test_single_level(self, env):
        traj = run_levels(
            level_specs=[_ls(5)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    def test_with_width(self, env):
        traj = run_levels(
            level_specs=[_ls(3, 4), _ls(2)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    def test_multi_level_width(self, env):
        traj = run_levels(
            level_specs=[_ls(2, 4), _ls(2, 2), _ls(2)],
            seed=42, max_moves=MAX_MOVES, env=env,
        )
        assert float(traj.score) > 0

    def test_verbose_logs(self, env, capsys):
        run_levels(
            level_specs=[_ls(3), _ls(2)],
            seed=42, max_moves=MAX_MOVES, env=env,
            verbose=True,
        )
        captured = capsys.readouterr()
        assert "Done." in captured.out
        assert "r/s" in captured.out


class TestFuse:

    def test_default_fuse_is_identical_to_explicit_full_fuse(self, env):
        """Omitting fuse_depth and explicitly fusing all inner levels
        produce the same score and actions for the same seed."""
        specs = [_ls(3, 4), _ls(2, 2), _ls(2)]

        traj_default = run_levels(
            level_specs=specs, seed=42, max_moves=MAX_MOVES, env=env,
        )
        traj_explicit = run_levels(
            level_specs=specs, seed=42, max_moves=MAX_MOVES, env=env,
            fuse_depth=2,  # all inner levels (3 levels, root excluded)
        )

        assert float(traj_default.score) == float(traj_explicit.score)
        default_actions = [int(traj_default.actions[i])
                           for i in range(int(traj_default.length))]
        explicit_actions = [int(traj_explicit.actions[i])
                            for i in range(int(traj_explicit.length))]
        assert default_actions == explicit_actions

    def test_search_finds_moves_with_fused_levels(self, env):
        """Partial fusion (fuse_depth < all inner) still finds moves."""
        specs = [_ls(3, 2), _ls(3, 2), _ls(3, 2), _ls(2)]
        traj = run_levels(
            level_specs=specs, seed=42, max_moves=MAX_MOVES, env=env,
            fuse_depth=1,
        )
        assert float(traj.score) > 0
        assert int(traj.length) > 0

    def test_width_works_at_fuse_boundary(self, env):
        """Width (P) at the fuse boundary level dispatches correctly."""
        specs = [_ls(3, 4), _ls(2, 2), _ls(2)]
        traj = run_levels(
            level_specs=specs, seed=42, max_moves=MAX_MOVES, env=env,
            fuse_depth=1,
        )
        assert float(traj.score) > 0
        assert int(traj.length) > 0

    def test_fuse_depth_zero(self, env):
        """fuse_depth=0 means only rollout is JIT'd, all levels are Python loops."""
        specs = [_ls(3, 2), _ls(3, 2), _ls(2)]
        traj = run_levels(
            level_specs=specs, seed=42, max_moves=MAX_MOVES, env=env,
            fuse_depth=0,
        )
        assert float(traj.score) > 0
        assert int(traj.length) > 0


class TestPmap:

    @pytest.mark.skipif(
        len(jax.devices()) < 2,
        reason="Requires at least 2 GPUs/devices",
    )
    def test_pmap_and_vmap_produce_identical_results(self, env):
        """Same config+seed with vmap (1 GPU) and pmap (2 GPUs) produce
        identical scores."""
        specs = [_ls(3, 2), _ls(3, 2), _ls(2)]

        traj_vmap = run_levels(
            level_specs=specs, seed=42, max_moves=MAX_MOVES, env=env,
            fuse_depth=1,
        )
        traj_pmap = run_levels(
            level_specs=specs, seed=42, max_moves=MAX_MOVES, env=env,
            fuse_depth=1, gpu_ids=[0, 1],
        )

        assert float(traj_vmap.score) == float(traj_pmap.score)

    def test_rejects_width_not_divisible_by_gpu_count(self, env):
        """P at the fuse boundary must be divisible by len(gpu_ids)."""
        # 3 levels with fuse_depth=1: fused=[_ls(3)], loop=[_ls(3, 3)], root=_ls(2)
        # The fuse boundary level has P=3, not divisible by 2 GPUs.
        specs = [_ls(3), _ls(3, 3), _ls(2)]
        with pytest.raises(ValueError, match="divisible"):
            run_levels(
                level_specs=specs, seed=42, max_moves=MAX_MOVES, env=env,
                fuse_depth=1, gpu_ids=[0, 1],  # 3 not divisible by 2
            )


class TestCheckpointResume:

    def test_resume_continues_from_checkpoint(self, env, tmp_path):
        """A run that's interrupted and resumed finishes with
        the correct total iterations."""
        log_file = str(tmp_path / "test_resume.jsonl")
        specs = [_ls(3, 2), _ls(5)]

        # Run 5 outer iterations (will complete and write checkpoint)
        run_levels(
            level_specs=specs, seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file,
        )

        # Read final entry — should exist and have all 5 iterations
        with open(log_file) as f:
            lines = [l.strip() for l in f if l.strip()]
        final = json.loads(lines[-1])
        assert final.get("final") is True

        # Now test resume: create a new run that will find the
        # completed checkpoint and return immediately
        log_file2 = str(tmp_path / "test_resume2.jsonl")
        # Manually create a non-completed checkpoint mid-run
        from nrpa.checkpoint import (
            checkpoint_path_from_log, save_checkpoint_v2, LevelState,
        )
        import jax.numpy as jnp

        ckpt_path = checkpoint_path_from_log(log_file2)
        config = {
            "num_levels": 2,
            "fuse_depth": 1,
            "levels": [{"n": 3, "p": 2, "adapt": "best",
                        "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
                       {"n": 5, "p": 1, "adapt": "best",
                        "alpha": 1.0, "gamma": 1.0, "beta": 1.0}],
            "seed": 42, "board_size": 23, "max_moves": MAX_MOVES,
        }
        policy = jnp.zeros(env.cache.num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        actions = jnp.full(MAX_MOVES, -1, dtype=jnp.int16)

        stack = [LevelState(
            level=1, iteration=3, sub_search=0,
            policy=policy, best_score=0.0,
            best_length=0, best_actions=actions, key=key,
        )]
        save_checkpoint_v2(ckpt_path, stack, config, elapsed_s=10.0)

        # Resume — should start from iteration 3
        traj = run_levels(
            level_specs=specs, seed=42, max_moves=MAX_MOVES, env=env,
            log_file=log_file2, board_size=23,
        )
        assert float(traj.score) > 0

        # Verify log has entries starting from iteration 4
        with open(log_file2) as f:
            log_lines = [l.strip() for l in f if l.strip()]
        first_iter = json.loads(log_lines[0])
        assert first_iter.get("outer_iter", 0) >= 4

    def test_resume_rejects_mismatched_fuse_depth(self, env, tmp_path):
        """Changing fuse_depth between runs raises ValueError."""
        from nrpa.checkpoint import (
            checkpoint_path_from_log, save_checkpoint_v2, LevelState,
        )
        import jax.numpy as jnp

        log_file = str(tmp_path / "test_fuse_mismatch.jsonl")
        ckpt_path = checkpoint_path_from_log(log_file)
        specs = [_ls(3, 2), _ls(3, 2), _ls(3)]

        config = {
            "num_levels": 3, "fuse_depth": 2,
            "levels": [
                {"n": 3, "p": 2, "adapt": "best",
                 "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
                {"n": 3, "p": 2, "adapt": "best",
                 "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
                {"n": 3, "p": 1, "adapt": "best",
                 "alpha": 1.0, "gamma": 1.0, "beta": 1.0},
            ],
            "seed": 42, "board_size": 23, "max_moves": MAX_MOVES,
        }
        policy = jnp.zeros(env.cache.num_lines, dtype=jnp.float32)
        key = jax.random.PRNGKey(42)
        actions = jnp.full(MAX_MOVES, -1, dtype=jnp.int16)

        stack = [LevelState(
            level=1, iteration=2, sub_search=0,
            policy=policy, best_score=0.0,
            best_length=0, best_actions=actions, key=key,
        )]
        save_checkpoint_v2(ckpt_path, stack, config, elapsed_s=10.0)

        # Try to resume with different fuse_depth
        with pytest.raises(ValueError, match="fuse_depth"):
            run_levels(
                level_specs=specs, seed=42, max_moves=MAX_MOVES, env=env,
                log_file=log_file, fuse_depth=1, board_size=23,
            )
