# YCB 011_banana — attribution and modifications

Source: https://ycb-benchmarks.s3.amazonaws.com/index.html

Dataset: The YCB Object and Model Set, by Berk C. Calli, Arjun Singh,
Aaron Walsman, Siddhartha Srinivasa, Pieter Abbeel, Aaron M. Dollar.
Google 16k scan of `011_banana`.

License: Creative Commons Attribution 4.0 International (CC BY 4.0).
License text: https://creativecommons.org/licenses/by/4.0/legalcode
No endorsement by the original authors is implied.
The package's Apache-2.0 code license does not replace this asset license.

Modifications (2026-09-16): rigid alignment of longitudinal XY principal axis
to +X, centering in XY, bottom at Z=-9 mm; texture preserved; four approximate
convex collision parts generated with CoACD. No scaling applied.
Original visual scan: 8,194 vertices / 16,384 triangles, approximately
197.05 × 72.91 × 36.74 mm after alignment.

Mass remains 0.12 kg for comparison with the previous simulation; it is not a
measurement of the user's real banana. Inertia/COM estimated from uniform-density
closed scan mesh. The object is rigid; skin deformation is not simulated.
`manifest.json` records source checksum, transforms and decomposition parameters.

Reproduction script: workspace `scripts/prepare_ycb_banana.py`.
Build-only packages: trimesh 5.1.0, coacd 1.0.14, scipy 1.18.1, numpy 2.5.3.
These are not required in the runtime Conda environment.
