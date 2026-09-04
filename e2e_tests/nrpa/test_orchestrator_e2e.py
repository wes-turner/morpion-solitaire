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


class TestResumeBelowTheRoot:
    """Resume from a checkpoint taken partway through a root iteration.

    The shape matters. `fuse_depth=1` leaves two levels running in Python
    below the root, so a frame published by run_level() is the one that
    reaches disk. With a single Python level its pre-iteration frame is always
    superseded by its own post-iteration frame before anything saves, and the
    properties that frame exists for go untested.

    The comparison matters too. Asserting only on the final best trajectory
    misses divergence, because the best is monotone: a corrupted random stream
    that fails to beat the running best leaves it unchanged. These compare the
    whole per-iteration log — candidate scores and policy norms included —
    plus the final policy vector.
    """

    # leaf (fused) | fuse boundary, batched P=2 | Python loop | root
    SPECS = [_ls(2), _ls(2, 2), _ls(2), _ls(3)]
    KW = dict(seed=42, max_moves=MAX_MOVES, fuse_depth=1)

    @staticmethod
    def _stream(log_file):
        """Everything the log records, per iteration and at the end."""
        out = []
        with open(log_file) as f:
            for line in f:
                if not line.strip():
                    continue
                e = json.loads(line)
                if e.get("final"):
                    out.append(("final", e["best_score"], e["best_length"],
                                tuple(e["actions"]), tuple(e["policy"])))
                else:
                    out.append((e["outer_iter"], e["best_score"],
                                e["cand_score"], e["policy_l2"]))
        return out

    def _run(self, env, log_file, crash_at=None):
        """Run, raising after the crash_at'th save. Returns (saves, crashed)."""
        import nrpa.checkpoint as ckptmod

        real_save = ckptmod.save_checkpoint_v2
        seen = [0]

        class Crash(Exception):
            pass

        def counting_save(path, stack, config, **kw):
            real_save(path, stack, config, **kw)
            n, seen[0] = seen[0], seen[0] + 1
            if crash_at is not None and n == crash_at:
                raise Crash()

        ckptmod.save_checkpoint_v2 = counting_save
        try:
            run_levels(level_specs=self.SPECS, env=env, log_file=log_file,
                       **self.KW)
            return seen[0], False
        except Crash:
            return seen[0], True
        finally:
            ckptmod.save_checkpoint_v2 = real_save

    def test_every_crash_point_resumes_to_the_same_run(self, env, tmp_path):
        """Crashing at any save and resuming reproduces the whole run."""
        reference_log = str(tmp_path / "reference.jsonl")
        total_saves, crashed = self._run(env, reference_log)
        assert not crashed
        reference = self._stream(reference_log)
        assert total_saves > 4, "shape should offer saves below the root"

        diverged = []
        for k in range(total_saves):
            log_file = str(tmp_path / f"crash{k}.jsonl")
            _, crashed = self._run(env, log_file, crash_at=k)
            assert crashed, f"save {k} did not crash"
            run_levels(level_specs=self.SPECS, env=env, log_file=log_file,
                       **self.KW)
            if self._stream(log_file) != reference:
                diverged.append(k)

        assert not diverged, (
            f"{len(diverged)}/{total_saves} crash points diverged from the "
            f"uninterrupted run: saves {diverged}"
        )

    def test_saves_land_below_the_root(self, env, tmp_path):
        """Both Python levels below the root contribute frames."""
        import nrpa.checkpoint as ckptmod

        real_save = ckptmod.save_checkpoint_v2
        depths = []

        def recording_save(path, stack, config, **kw):
            depths.append(len(stack))
            real_save(path, stack, config, **kw)

        ckptmod.save_checkpoint_v2 = recording_save
        try:
            run_levels(level_specs=self.SPECS, env=env,
                       log_file=str(tmp_path / "d.jsonl"), **self.KW)
        finally:
            ckptmod.save_checkpoint_v2 = real_save

        # Root x3; the level below it twice per root iteration; the fuse
        # boundary twice per one of those. Pinning the counts, not just the
        # depths, is what keeps the rate a tested property -- it is the whole
        # point of saving below the root, and the crash-point test above
        # explores exactly as many positions as there are saves.
        assert depths.count(1) == 3, f"root saves: {depths.count(1)}"
        assert depths.count(2) == 6, f"level-3 saves: {depths.count(2)}"
        assert depths.count(3) == 12, f"boundary saves: {depths.count(3)}"

    def test_checkpoints_are_strict_json(self, env, tmp_path):
        """No -Infinity: a not-yet-scored level is stored as null."""
        def reject_nonstandard(token):
            raise AssertionError(f"non-standard JSON token {token!r}")

        seen_null = []
        import nrpa.checkpoint as ckptmod

        real_save = ckptmod.save_checkpoint_v2

        def checking_save(path, stack, config, **kw):
            real_save(path, stack, config, **kw)
            with open(path) as f:
                data = json.load(f, parse_constant=reject_nonstandard)
            seen_null.extend(
                fr for fr in data["stack"] if fr["best_score"] is None
            )

        ckptmod.save_checkpoint_v2 = checking_save
        try:
            run_levels(level_specs=self.SPECS, env=env,
                       log_file=str(tmp_path / "j.jsonl"), **self.KW)
        finally:
            ckptmod.save_checkpoint_v2 = real_save

        assert seen_null, "expected some frame to be saved before it scored"


class TestSequentialWidthFallsBackToRoot:

    def test_wide_root_disables_sub_root_saves(self, env, tmp_path, capsys):
        """A sequentially dispatched width cannot be resumed mid-iteration."""
        import nrpa.checkpoint as ckptmod

        real_save = ckptmod.save_checkpoint_v2
        depths = []

        def recording_save(path, stack, config, **kw):
            depths.append(len(stack))
            real_save(path, stack, config, **kw)

        ckptmod.save_checkpoint_v2 = recording_save
        try:
            run_levels(
                level_specs=[_ls(3, 2), _ls(2), _ls(2, 2)],  # root P=2
                seed=42, max_moves=MAX_MOVES, env=env, fuse_depth=1,
                log_file=str(tmp_path / "wide.jsonl"),
            )
        finally:
            ckptmod.save_checkpoint_v2 = real_save

        assert set(depths) == {1}, f"expected root-only saves, got {set(depths)}"
        assert "root iterations only" in capsys.readouterr().out

    def test_wide_middle_level_disables_sub_root_saves(self, env, tmp_path, capsys):
        """A width>1 Python level above the fuse boundary also triggers it.

        The boundary level dispatches its width batched and stays resumable;
        the level above it does not, so this covers the branch the root-width
        case does not.
        """
        import nrpa.checkpoint as ckptmod

        real_save = ckptmod.save_checkpoint_v2
        depths = []

        def recording_save(path, stack, config, **kw):
            depths.append(len(stack))
            real_save(path, stack, config, **kw)

        ckptmod.save_checkpoint_v2 = recording_save
        try:
            run_levels(
                # boundary P=2 is fine; the level above it at P=2 is not.
                level_specs=[_ls(2), _ls(2, 2), _ls(2, 2), _ls(2)],
                seed=42, max_moves=MAX_MOVES, env=env, fuse_depth=1,
                log_file=str(tmp_path / "midwide.jsonl"),
            )
        finally:
            ckptmod.save_checkpoint_v2 = real_save

        assert set(depths) == {1}, f"expected root-only saves, got {set(depths)}"
        out = capsys.readouterr().out
        assert "root iterations only" in out
        assert "level 3" in out, out

    def test_frames_are_numbered_contiguously_up_to_the_root(self, env, tmp_path):
        """Three Python levels, so level numbering is exercised beyond k=1.

        `make_level_fn` numbers each level `fuse_depth + k + 1`. With only two
        Python levels that expression is only ever evaluated at k=0 and k=1,
        so an error that first appears at k=2 goes unseen. A misnumbered frame
        is not a cosmetic problem: frames are sorted by level to build the
        saved stack, so one numbered above the root displaces the root from
        `stack()[0]`, and resume reads a sub-root frame as the root state.
        """
        import nrpa.checkpoint as ckptmod

        real_save = ckptmod.save_checkpoint_v2
        stacks = []

        def recording_save(path, stack, config, **kw):
            stacks.append([frame.level for frame in stack])
            real_save(path, stack, config, **kw)

        # fused=[L1]; Python levels L2 (boundary), L3, L4; root L5.
        specs = [_ls(2), _ls(2, 2), _ls(2), _ls(2), _ls(3)]
        root = len(specs)
        ckptmod.save_checkpoint_v2 = recording_save
        try:
            run_levels(level_specs=specs, seed=42, max_moves=MAX_MOVES,
                       env=env, fuse_depth=1,
                       log_file=str(tmp_path / "three.jsonl"))
        finally:
            ckptmod.save_checkpoint_v2 = real_save

        assert stacks, "no save observed"
        # Ordered, not a set. The label is not decoration: enter_iteration
        # drops by `lvl > state.level` and stack() sorts by it, so ordering is
        # what the number is for. Two Python levels can be labelled correctly
        # while three are permuted, and a permutation makes a middle level
        # drop its own parent's frame -- leaving that level absent from the
        # stack and restarting it from zero while its child resumes mid-loop.
        for levels in stacks:
            assert levels == list(range(root, root - len(levels), -1)), (
                f"stack levels {levels} are not contiguous and descending "
                f"from the root at {root}"
            )
        assert max(len(l) for l in stacks) == 4, "expected a four-deep stack"


class TestEarlyKillAfterResume:

    # Two Python levels below the root, so a crash can land inside a root
    # iteration as well as on its boundary.
    SPECS = [_ls(2), _ls(2, 2), _ls(2), _ls(3)]
    KW = dict(seed=42, max_moves=MAX_MOVES, fuse_depth=1)

    def test_warmup_is_measured_on_the_run_clock_not_the_resume_clock(
            self, env, tmp_path):
        """Iteration 0's recorded duration is total elapsed, not the resumed part.

        `start_time` is rewound by the time already served, so `elapsed` spans
        the whole of iteration 0 while `iter_elapsed` spans only the part that
        ran after the resume. The early-kill estimator subtracts the warmup
        from `elapsed`, so taking it off the wrong clock leaves the entire
        pre-crash duration inside the steady-state estimate, multiplied by
        every remaining iteration.

        Both candidate clocks are logged for the same iteration, so this is an
        identity rather than a threshold: the warmup must equal one of them
        and not the other, whatever the two happen to measure. A comparison
        against a margin would be a timing test wearing a disguise -- it would
        hold or not depending on how much of iteration 0 the crash consumed.
        """
        import nrpa.checkpoint as ckptmod

        real_save = ckptmod.save_checkpoint_v2
        saves = [0]

        class Crash(Exception):
            pass

        def crashing_save(path, stack, config, **kw):
            real_save(path, stack, config, **kw)
            saves[0] += 1
            if saves[0] == 4:          # still inside root iteration 0
                raise Crash()

        log_file = str(tmp_path / "warm0.jsonl")
        ckptmod.save_checkpoint_v2 = crashing_save
        try:
            run_levels(level_specs=self.SPECS, env=env, log_file=log_file,
                       **self.KW)
            raise AssertionError("expected a crash")
        except Crash:
            pass
        finally:
            ckptmod.save_checkpoint_v2 = real_save

        with open(str(tmp_path / "warm0.ckpt.json")) as f:
            assert json.load(f)["stack"][0]["iteration"] == 0, (
                "crash did not land inside root iteration 0"
            )

        warmups = []

        def watching_save(path, stack, config, **kw):
            if len(stack) == 1:
                warmups.append(kw.get("iter_0_elapsed"))
            real_save(path, stack, config, **kw)

        ckptmod.save_checkpoint_v2 = watching_save
        try:
            run_levels(level_specs=self.SPECS, env=env, log_file=log_file,
                       **self.KW)
        finally:
            ckptmod.save_checkpoint_v2 = real_save

        with open(log_file) as f:
            first = next(json.loads(l) for l in f
                         if l.strip() and json.loads(l).get("outer_iter") == 1)
        assert warmups and warmups[0] is not None
        assert first["elapsed_s"] > first["iter_elapsed_s"], (
            "the resume did not split iteration 0, so the two clocks agree "
            "and this test cannot tell them apart"
        )
        assert round(warmups[0], 3) == first["elapsed_s"], (
            f"warmup recorded as {warmups[0]}, which is the resumed-part clock "
            f"({first['iter_elapsed_s']}) rather than the run clock "
            f"({first['elapsed_s']})"
        )

    # The two below assert on the bookkeeping rather than on whether a kill
    # happens. Timing outcomes are a blunt instrument here: a warmup estimate
    # that is merely wrong, rather than missing, still kills eventually, just
    # a iteration or two later than it should — which no assertion on the
    # final state can distinguish.

    def test_warmup_is_recorded_into_the_checkpoint(self, env, tmp_path):
        """Iteration 0's duration reaches disk, so a later resume inherits it."""
        import nrpa.checkpoint as ckptmod

        real_save = ckptmod.save_checkpoint_v2
        at_root_saves = []

        def recording_save(path, stack, config, **kw):
            real_save(path, stack, config, **kw)
            if len(stack) == 1:
                at_root_saves.append(kw.get("iter_0_elapsed"))

        ckptmod.save_checkpoint_v2 = recording_save
        try:
            run_levels(level_specs=self.SPECS, env=env,
                       log_file=str(tmp_path / "warmup.jsonl"), **self.KW)
        finally:
            ckptmod.save_checkpoint_v2 = real_save

        assert at_root_saves, "no root save observed"
        assert all(v is not None for v in at_root_saves), (
            "checkpoint carries no warmup estimate, so a resumed run could "
            "never early-kill"
        )

    def test_resume_does_not_remeasure_the_warmup(self, env, tmp_path):
        """Iteration 0 ran once; resuming later must not revise its duration.

        Keying the measurement off the iteration the loop *starts* at, rather
        than off iteration 0, silently rewrites the restored value with the
        whole elapsed time on the first iteration after a resume.
        """
        import nrpa.checkpoint as ckptmod

        real_save = ckptmod.save_checkpoint_v2
        root_saves = [0]

        class Crash(Exception):
            pass

        def crashing_save(path, stack, config, **kw):
            real_save(path, stack, config, **kw)
            if len(stack) == 1:
                root_saves[0] += 1
                if root_saves[0] == 2:
                    raise Crash()

        log_file = str(tmp_path / "warm2.jsonl")
        ckptmod.save_checkpoint_v2 = crashing_save
        try:
            run_levels(level_specs=self.SPECS, env=env, log_file=log_file,
                       **self.KW)
            raise AssertionError("expected a crash")
        except Crash:
            pass
        finally:
            ckptmod.save_checkpoint_v2 = real_save

        with open(str(tmp_path / "warm2.ckpt.json")) as f:
            restored = json.load(f)["iter_0_elapsed"]
        assert restored is not None

        seen = []

        def watching_save(path, stack, config, **kw):
            seen.append(kw.get("iter_0_elapsed"))
            real_save(path, stack, config, **kw)

        ckptmod.save_checkpoint_v2 = watching_save
        try:
            run_levels(level_specs=self.SPECS, env=env, log_file=log_file,
                       **self.KW)
        finally:
            ckptmod.save_checkpoint_v2 = real_save

        assert seen and set(seen) == {restored}, (
            f"warmup estimate changed across the resume: restored {restored}, "
            f"then saved {sorted(set(seen))}"
        )
