# Dual-softbody ROS environment integration

Goal: make the user's normal bridge launch run a real three-flex UR5e/AG95 scene.
Spec: ../specs/2026-09-16-dual-softbody-grasp-design.md, plus user's explicit request to switch the environment.

Constraints: no real hardware or inference changes; no banana attachment; existing rigid variants remain selectable. No git repository, so no worktree/commits. Use persistent isolated MuJoCo 3.13 instead of upgrading shared 3.6.

- [x] Add independent softbody model/environment; compile robot mounting into kinematic tree, remove rigid banana and pad surfaces, attach native trilinear pads to dynamic fingers. Tests: model structure, mass, rotation, reset, 10 ms step, actual gripper state, tetrahedral health.
- [x] Add deforming textured banana surface and validate both camera views against physics.
- [x] Route ycb_soft in FruitScene; preserve seven-dimensional action/state and camera contract. Test old and new paths.
- [x] Create persistent 3.13 runtime and make launch choose it explicitly; switch launch default to ycb_soft and log loaded mode/version. Keep capsule/ycb selectable.
- [x] Run complete scene motion/empty-jaw checks, headless ROS state/action/images smoke test, rendering timings, regression suite, package build, independent review.
- [x] Update primary README and handoff with exact startup commands, actual full-scene results, remaining grasp limitations.

Deferred validation: full robot banana grasp/lift and simultaneous viewer/policy real-time performance are not passed. Measured physics exceeds 10 ms wall time; integration report records this limitation.
