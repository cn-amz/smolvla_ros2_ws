# Residual training environment implementation plan

Goal: build the approved single-environment privileged lift-and-hold training pipeline and verify a 2048-transition CPU PPO smoke run. This is not a 20k convergence experiment or full placement training.
Spec: docs/RL_LOCAL_DESIGN_15000_20260921.md; measured baseline: docs/RL_15000_RESOURCE_REPORT_20260922.md.
Constraints: no Git initialization, no hardware/ROS commands, no modifications to original gello runtime, no upgrades to patched MuJoCo or inference environments, one frozen GPU model, preserve rendering warmup/RTC/physics guards.

1. Create isolated .venv-rl with CPU torch and pinned SB3/Gymnasium; record resolved requirements. Install independently of existing two runtimes.
2. Test pure action limiter and lift reward state machine before implementation: zero identity, finite rejection, bounds/slew, table start not drop, transient lift not success, 2s continuous success once, stable-lift then drop, reset clears timers.
3. Add rl/banana_residual/worker.py: trusted inherited pipe, persistent GPU runtime and patched simulator child. Reset clears chunk/noise/episode IDs, render warmup, simulation clock delay=0. Return five physical metrics per transition via an optional baseline-worker response field; existing baseline behavior unchanged.
4. Add env.py Gymnasium adapter: low-dimensional privileged observation, bounded residual action, 30s timeout distinct from task termination, errors fail closed. Add config and standalone training script with resource monitoring.
5. Run unit/integration tests, Gymnasium/SB3 check_env, zero-residual comparison against stored warmed baseline and bounded residual probes. Then 2048 transitions only; save policy/optimizer/VecNormalize, reload, verify action equivalence and deterministic evaluation. Resource sampler labels rollout and PPO update separately. Abort on physics errors without fabricating transitions.
6. Save configs, versions, hashes, raw trajectories, reward terms, logs, resources, checkpoint and final report. Report training health separately from success; no claim of convergence.

Status 2026-09-22: isolated CPU environment and Gym interface established; 10 learner tests and 5 physical-interface tests pass. Zero-residual 30s trajectory exactly matches baseline. One 512-sample PPO update completed; run aborted at 927 healthy training transitions on reproducible softbody protection. 2048-step validation and robot checkpoint/evaluation remain unverified. Fixed successful-update checkpoint persistence and verified it with a CPU-only Pendulum unit test, without restarting robot training. Full report: docs/RL_TRAINING_ENV_REPORT_20260922.md.
