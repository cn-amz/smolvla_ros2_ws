# RL resource baseline implementation plan

Goal: measure the frozen 15000 RTC package and actual synchronous softbody sampling, preserving raw resource and trajectory evidence.
Spec: docs/RL_LOCAL_DESIGN_15000_20260921.md, resource/baseline phases only.
User authorized testing and saving results. Execute inline; workspace is not a Git repository. Do not install/upgrade dependencies or touch production/hardware control.

1. Add scripts/rl_probe/test_contracts.py before implementation: test 50 Hz model interpolation at 100 Hz dispatch, 25-point RTC consumption, invalid action rejection, and exactly five 10 ms bridge steps per transition.
2. Add scripts/rl_probe/contracts.py with schedule_actions and require_transition_dt. Run unittest and retain output.
3. Add scripts/rl_probe/resources.py: timestamped 500 ms GPU sampling, owned-process RSS/CPU, host RAM, phase labels; write raw JSONL and per-phase sampled peaks. GPU values are device-wide; RSS sum may double-count shared pages.
4. Add scripts/rl_baseline.py: policy interpreter owns one TRT FP32 runtime; patched MuJoCo child uses a private inherited pipe. Explicit SoftBodyEnvironment, FruitScene injection, reset, real RGB, existing scheduler, fixed diffusion seed, normalized RTC history and logical delay zero. Run 20 Hz groups with physical checks every 10 ms; log raw actions, state, flex geometry, contact force diagnostics, and simulation time. Save camera JPEGs at inference cadence. No reward or PPO update.
5. Verify hashes, package versions, cache inventory and code hashes. Run a short smoke test then three 30 s fixed-layout repeat episodes. Capture startup/self-test/inference/render/physics/IPC/persistence and whole-loop timing. Stop on physics failure; keep failure artifacts.
6. Verify counts, timestamps, finite values and resource samples; aggregate a Markdown report with measured peaks, throughput, conditional training-time estimates, failure status and limits. No claim of PPO memory measurement or task success.

Completed 2026-09-22: 5 contract/integration checks passed; 20-transition smoke passed; 3×30 s resource baseline completed; first-render pixel transient isolated and explicit warmup added; 2×30 s warmed repeats completed with identical recorded trajectories. Report: docs/RL_15000_RESOURCE_REPORT_20260922.md. No PPO update was run.
