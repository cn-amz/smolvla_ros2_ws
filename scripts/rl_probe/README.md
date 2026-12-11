# 15000 RTC resource probe

实验日志和模型输出统一放到 `experiments/reinforcement-learning/runs/`；报告阅读版见[训练与评测导航](../../docs/reinforcement-learning/README.md)。

Simulation only; no ROS publisher, hardware connection, RL optimizer or dependency installation.

Run from the workspace with a **new** output directory (existing directories are refused):

```bash
bash scripts/run_rl_baseline.sh --output experiments/reinforcement-learning/runs/rl-resource-new-run --episodes 3 --transitions 600
```

One transition = five 10 ms bridge steps. Model points remain 20 ms apart, interpolation uses the existing scheduler, inference runs every ten transitions, and physics pauses during inference. RTC delay is zero in simulation time. Residuals are zero. Gripper targets are clipped to [0,1], arm targets by the existing environment joint limits; no new slew-rate limiter. Both camera images come from the physical state. Seed/layout repeat across episodes, so they are repeatability/performance probes, not independent success-rate samples.

- `manifest.json`: model hash verification, versions, GPU library path, hardware, source hashes, original cache inventory, simulator configuration.
- `summary.json`: status, startup/self-test, per-episode throughput, component timing, resource summaries.
- `resources.jsonl`: independent sampler process, approximately 500 ms intervals; device-wide GPU MiB/utilization/temperature/power and test-process RSS/CPU. Sampled maxima may miss subinterval spikes. Summed RSS double-counts shared pages.
- `episode_*_physics.jsonl`: every 10 ms state, action, actually applied control, banana flex position/clearance, finger contacts and normal-force magnitude sum diagnostics.
- `episode_*_transitions.jsonl`: measured 20 Hz transition timing and final physical metrics.
- `episode_*_images`: side-by-side wrist/external JPEG frames at 2 Hz simulated time plus state/chunk/normalized RTC output in NPZ files.
- `failure.txt`, `simulation_failure.txt`, `simulation.log`: retained if a failure occurs. Inspect any simulator-generated failure snapshot path too.

Rollout wall-clock speed includes inference, physics, IPC, metrics and image/trajectory persistence. It excludes startup/reset and excludes PPO update. Do not report it as measured PPO training speed. Contact force is the sum of individual normal-force magnitudes, not net upward support force. No automated grasp or full-task success claim is made by this script.

Run contract tests with:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python -m unittest discover -s scripts/rl_probe -p 'test_contracts.py'
```

Actual MuJoCo integration test: `.venv-mujoco313/bin/python scripts/rl_probe/test_simulation_integration.py`.

The final probe explicitly renders and discards one frame after each reset before policy input; warmup duration is recorded separately. This removes the observed first-use external-renderer pixel transient.
