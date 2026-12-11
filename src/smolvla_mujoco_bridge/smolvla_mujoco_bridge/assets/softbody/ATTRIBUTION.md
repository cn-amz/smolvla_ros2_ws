# Experimental derived volumetric assets

`banana.npz` is derived from YCB 011_banana (CC BY 4.0), not a new scan.
See [original asset attribution](../ycb_banana/ATTRIBUTION.md) for authors,
source URL, original archive checksum and transformation.

`pad.npz` is derived from the AG95 vendor `visual/finger_pad.stl` in
`gello_teleop/models/ag95_vendor`. Its upstream Apache-2.0 license is retained
in that directory as `LICENSE.apache-2.0`.

Both were simplified and tetrahedralized. Shapes are approximations; elastic
constants and mass are unmeasured experimental assumptions. Neither asset has
passed the material stability/grasp qualification. See `manifest.json` for
source and generated checksums, exact dependencies and mesh counts.
