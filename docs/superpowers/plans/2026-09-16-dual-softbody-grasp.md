# Dual Softbody Grasp Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add genuinely deformable YCB banana and AG95 pads without changing inference or rigid defaults.

**Architecture:** Offline tetrahedral assets feed a local MJCF builder. An independent scene adapter owns node state, contacts and rendering; physics qualification precedes policy use.

**Tech Stack:** MuJoCo 3.6.0, NumPy, Python 3.12; meshing dependencies only in the existing temporary asset virtualenv.

**Spec:** `docs/superpowers/specs/2026-09-16-dual-softbody-grasp-design.md` (approved).

## Global Constraints

- Work only in `smolvla_ros2_ws`; no shared planning, hardware or inference edits.
- Preserve capsule/YCB modes and default startup.
- Banana mass 0.12 kg, Young 50 kPa, Poisson .35; pads Young 300 kPa, Poisson .40; damping .001 s; friction .8. These are uncalibrated trial values.
- Physics timestep .001 s, 10 substeps per .01 s control tick; never fake realtime by reducing simulated time.
- No banana rigid core, attachment, qpos projection or stale-image threshold changes.
- Mesh/render alignment, finite state, positive tetra volumes, contact penetration and real-time performance must be measured, not assumed.
- This workspace is not a Git repository. Save files in place; no worktree/commit possible and no implicit git initialization.

## Task 1: Validated tetrahedral assets and material configuration

**Files:** create `smolvla_mujoco_bridge/softbody_mesh.py`, `test/test_softbody_mesh.py`, `scripts/prepare_softbody_assets.py`, `assets/softbody/*` under the bridge package (scripts at workspace root).

**Interfaces:** `validate_mesh(points, elements) -> volumes`, `lumped_masses(points, elements, mass) -> ndarray`, `load_materials(path=None) -> dict`. Points Nx3 metres, elements Mx4 integer, positive signed volumes; reject nonfinite, disconnected, degenerate meshes.

- [ ] Write hand-derived tetrahedron tests: unit tetra volume 1/6, mass .12 split equally .03; disconnected mesh and inverted element rejected.
- [ ] Run `python -m unittest discover -s src/smolvla_mujoco_bridge/test -p test_softbody_mesh.py` and record missing implementation failure.
- [ ] Implement determinant volumes and accumulate one quarter of each element mass onto its four vertices. Validate E>0, -1<nu<.5, damping>=0, mass>0, finite values.
- [ ] Run same tests green; generate low-resolution volume from watertight simplified YCB surface, not convex hull. Generate pads from actual visual dimensions. Record source SHA256, mesh counts, quality, generator version, texture mapping and license.

```python
volumes = np.linalg.det(points[elements[:, 1:]] - points[elements[:, :1]]) / 6
mass = np.zeros(len(points))
np.add.at(mass, elements.ravel(), np.repeat(volumes / volumes.sum() * total_mass / 4, 4))
```

## Task 2: Actual three-flex MJCF and material qualification

**Files:** create `smolvla_mujoco_bridge/softbody_model.py`, `test/test_softbody_model.py`, `scripts/probe_softbody_materials.py`.

**Interfaces:** `build_material_model(name, material, pinned=False) -> MjModel` for isolated material tests; later scene builder consumes same mesh/material data. Diagnostics take model/data rather than assuming a banana geom ID.

- [ ] Write real MuJoCo tests requiring deformable nodes, correct mass, pins restricted to pad rear face, finite settling, no inverted elements.
- [ ] Observe failure; build 3D flex with explicit nodal bodies and three slider dofs, lumped mass, elasticity, no edge equalities. Pinned mass is accounted on the parent.
- [ ] Test compression/recovery in a controlled fixture; record force/displacement and timestep timing. Reject inversion/nonfinite immediately; do not continue to policy on failed qualification.
- [ ] Render deformed nodes and verify no fixed visual shell. Use barycentric texture skin binding; test translation invariance and UV seams independent of physics topology.

```python
assert model.nflex == 1
assert model.flex_dim[0] == 3
assert np.all(np.isfinite(data.qpos))
assert np.all(current_volumes > 0)
```

## Task 3: Independent robot scene adapter and flex contact diagnostics

**Files:** create `smolvla_mujoco_bridge/softbody_scene.py`, `smolvla_mujoco_bridge/softbody_contacts.py`, `test/test_softbody_scene.py`; modify bridge scene selection only.

**Interfaces:** `SoftFruitScene` implements `reset/state/step/rgb_pair/render_viewer/close` exactly as `FruitScene`; `state()` returns float32 shape(7,). Contact report distinguishes flex IDs, normal forces left/right, non-pad support, minimum distances and node deformation.

- [ ] Test reset reproducibility, .01 s step, 7D actual feedback, old modes unchanged; run red.
- [ ] Flatten robot MJCF, remove banana body and obsolete references, old pad collision/visual geometries; add banana flex and two rear-pinned pad flexes. Deduct nodal pad mass from old inertial representation with positive-definite inertia check.
- [ ] Reuse mount/camera calibration helpers; implement recorded layout without banana_free; set initial arm pose and actual gripper reset once, never during stepping.
- [ ] Use `contact.flex` before `contact.geom`; guard -1; test real flex-flex contacts in a symmetric fixture before full robot.
- [ ] Run green plus rigid regression. Add actual deformed textured RGB rendering checks for both cameras.

## Task 4: Grasp validation, gated launch and documented handoff

**Files:** create `scripts/probe_softbody_grasp.py`; modify bridge launch, setup package data, README, `docs/BANANA_CONTACTS.md`; add measured report in `docs/`.

- [ ] Fixed no-policy close/lift50mm/hold2s/release fixture; record every substep and reject table/metal support as success. Banana clearance>=30mm, relative slip<=5mm, contact penetration<=1mm.
- [ ] Benchmark headless then two RGB cameras then viewer then inference separately; log p50/p95/p99, real-time factor, image gaps and holds. Unavailable GUI/policy checks explicitly remain unverified.
- [ ] Expose `banana_model:=ycb_soft` only after physics/visual qualification, with original defaults untouched; otherwise document an offline-only prototype and exact failing gate.
- [ ] Build package and rerun rigid tests; update README executable commands only for qualified implemented modes. Report all failed/unverified acceptance items honestly.

## Execution record

2026-09-16: implementation approved. Inline execution; start with assets and isolated material tests. No runtime or real-hardware processes will be restarted automatically.

### Checkpoint: numerical qualification failed

- [x] Mesh/material/barycentric unit tests written red, implemented, green (7).
- [x] Banana and pad volume assets generated with source hashes and UV metadata.
- [x] Actual MuJoCo material fixture tests written red and green (4).
- [x] Automatic-reset/inversion diagnostic guard tests written red and green (2).
- [x] Run 10 s target gravity/load qualification: both fail in first milliseconds; saved JSON report.
- [x] Rigid regression: 7 gripper + 2 YCB + 21 other bridge tests pass; package builds and installed assets load.
- [ ] Improve/remesh slender elements and review full-node versus interpolated-volume architecture before proceeding.
- [ ] Complete recovery/skin, independent robot adapter, grasp and realtime qualification (Tasks 2–4).

See `docs/SOFTBODY_MATERIAL_VALIDATION.md`. This is NOT a completed feature. No soft ROS launch option is enabled.

### 2026-09-17 approved continuation: reduced-order volumetric flex

User approved testing interpolated volume degrees of freedom. Preserve full-node
fixtures for comparison. Use `build_material_model(..., representation='trilinear')`
as an explicit opt-in; original default remains `full`.

- [x] Add failing real MuJoCo tests: free banana retains mass .12 kg and actual
  deformation with 24 independent coordinates; pad rear interpolation nodes
  attached to mount, front nodes free; no rigid banana geom.
- [x] Compile native `flexcomp type=direct dof=trilinear` using the existing
  tetrahedral geometry. Geometry and deformation DOFs are separate. Follow native
  self-collision restrictions and document that folded-over shapes are outside scope.
- [ ] Run existing every-step inversion/reset guard for 10 s at .001 s; perform
  force loading/unloading and report residual deformation, not translation.
- [x] Keep material values fixed during the representation comparison. Preserve
  total mass including fixed pad-node mass. No fictitious force or damping tuning.
- [ ] If stable, test actual flex-flex contact and render deformed geometry;
  only then continue full robot adapter/texture/grasp tasks. Save measured results,
  update README without exposing an unqualified policy mode.

### 2026-09-17 checkpoint: stable materials, grasp gate still fails

- [x] Single-material 10 s stability report saved for trilinear at .001 s.
- [x] Pad load/recovery regression passes; frictionless platen contact uses condim=1.
- [ ] Complete measured 5% material-strain/recovery qualification (platen stroke alone is insufficient).
- [x] Three-flex fixture and strict grasp gates implemented; mocap mounts explicitly NOT AG95 proof.
- [x] Save 3.6 constraint-allocation failure and isolated 3.13 discrete/CG comparison.
- [x] 3.13 9 mm stroke completes 7 s without inversion but loses grasp; 12 mm stroke inverts pad.
- [x] 27 softbody tests, 30 rigid bridge regression tests pass; colcon package build succeeds.
- [ ] Resolve compressive contact stability and fixture grip before robot/texture integration.

Original Conda environment remains MuJoCo 3.6.0. Temporary 3.13 environment only;
no runtime/policy/real robot changes, no `ycb_soft` launch exposure. Formal grasp
reports return exit 2 for failed physical gates even when numerically stable.
