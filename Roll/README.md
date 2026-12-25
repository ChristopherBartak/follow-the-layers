# Follow the Layers 5 • Reconstructing multiple surfaces

Start with the short replay. It shows a real improvement and a real regression on the same part of PHerc. 139. The full experiment below creates anonymous patches automatically. A separate correction tool uses guide points to recover one winding at a time. No mesh ID constitutes approval of a physical sheet.

## Quick test on Linux

Use Python 3.12 and g++ with C++17. Start from the Roll directory in a clean copy of Source. Set the absolute PYTHONPATH and run in a new private output directory. The first test is offline and generates a toy switch.

~~~bash
python -m pip install -r ../Stack/requirements.txt
export PYTHONPATH="$(pwd):$(cd ../Stack && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python test_roll.py
mkdir experiment
cd experiment
export STACK_CACHE="$PWD/cache" STACK_EXTRA="$PWD/cache" ROLL_CACHE="$PWD/cache"
python ../trace.py --smoke --out synthetic
~~~

Read the [archive license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and [PHerc. 139 notice](https://scrollprize.org/data_browser/PHerc0139) before requesting data. Credit Biblioteca Nazionale di Napoli, the scan and model teams, segmenters, annotators and the Vesuvius Challenge. This software was written and tested with AI assistance. Third-party materials retain their own terms.

~~~bash
python ../demo.py --fetch --out replay
~~~

The demo retrieves 175 prediction block positions and two released reference surfaces. It uses nine simulated clicks per winding. Only those depths are passed to the correction routine. Count all other testable grid locations in the owned tile interior. The released meshes are imperfect depth references. A depth error above eight voxels is a warning, not proof of a sheet jump.

| Winding | V4 errors above 8 | Calibrated offset | Corrected |
|---|---:|---:|---:|
| W44 | 2,186 | 1,692 | 601 |
| W39 | 1,865 | 1,877 | 2,413 |

Inspect the three ordinary XYZ surface folders and review.npz. Look first at the changes mask. Do not overwrite a trusted trace. The native previews mask endpoints of jumps above eight voxels, while the quantitative comparison uses the same original support for all methods. The diagnostic guide_field in the archive must never be treated as observed material.

## Trace a tile with your own guides

Run ../trace.py with --tile R31 --out NAME and repeated --xyz X Y Z triples at full scan resolution. Add --fetch on first use. Existing run/R31.npz takes precedence. Use a clean work folder with the correct coordinate frame. Choose points on the same sheet, avoiding damaged edges. The routine rounds transverse coordinates to the nearest grid sample. No-click extraction is available through grow.py. The example directory in the private evaluation contains exact original commands for four cases.

The R tile grid uses the 2.399 µm scan 20260102150214, level 2. R followed by i and j starts at XYZ [2112 + 768j, 1536, 2112 + 768i]. Each tile covers 960 X, 1344 Y and 960 Z voxels. The opposite experiment uses Y = 3648. It has its own working folder. The first-volume click tool is intentionally restricted to its original frame. A local prediction ridge is measured along Y at six-voxel X and Z steps. Binary thresholded recto predictions from the archive provide the initial observations. Neither those predictions nor independent training of the upstream networks are claimed here.

## How it works

1. The C++ forest groups nearby ridge centers. A component cannot hold two depths at one grid coordinate. Proposals below 2.5% of a tile grid are discarded.
2. Adjacent patches must share at least 45 identical ridge observations, agree at 97% or more of common cells and receive at least 85% of the shared votes in both directions. A discrepancy above five depth voxels, a repeated source tile or a conflict elsewhere in the enlarged group prevents a join. Depth disputes are masked. Each quad belongs to one tile by a fixed midpoint split.
3. Four measured corners and edges no steeper than eight depth voxels are required. Retain face-connected components with at least 100 quads. Projected area is the number of quads times (6 × 0.0009596 cm)². This excludes duplicate ownership, missing faces and extra area due to tilt. Multiple different physical layers can project onto the same XZ rectangle. The core statistic erodes each face mask by one cell.
4. Fit flat coordinates with the existing metric integration solver. Check the local determinant, then check the signed area of both packed triangles per quad. Report mean absolute fractional edge-length error, weighted by each patch's face count. Passing these tests cannot establish winding identity.
5. Render directly from raw CT only in the first volume at X 2176–3839, Y 1920–2687 and Z 4480–7551. Offset observed ridge depth by minus two level-2 voxels. Sample 6 × 6 intensities per eligible quad, interpolating in Y. The inverse bilinear map draws these samples into a locally flattened raster. Reject absent CT blocks and quads straddling a slab boundary. The resulting dark bands are missing samples. The PNG masks are authoritative. JPEGs are for review and do not preserve original intensity precision.
6. In the separate guided experiment, calibrate depth from the median guide residual, capped at 2.5 voxels. Transport slopes from neighboring sheets by a Poisson solve and correct the displacement using a smooth fit to sparse guides. Let observed components compete, favoring existing seeded traces. Restrict replacement by local support, distance to a guide and residual spread. Keep the original coverage mask for the paired results. A proposal can still move to another sheet. Automatic changes should be reviewed.

## Reproduce the full experiment

Allow several GiB of local space and network traffic. Raw CT processing streams 1,872 block positions. Run the Stack benchmark with --fetch --benchmark --render in a separate clean working directory using the same STACK_CACHE, then point STACK_RUN to its output. The new scoring code requires stackA2.npz through stackG2.npz and truthA.npz through truthG.npz. Run from the new experiment directory above.

~~~bash
python ../inputs.py
python ../grow.py
python ../stitch.py
python ../native.py
python ../unfold.py
python ../texture.py
python ../paint.py
python ../trial.py
python ../profiles.py
python ../identity.py
python ../audit.py
python ../examples.py
python ../meshpack.py pack Private/Roll run/uv
python ../view5.py Review.html
python ../meshpack.py Private/Roll p0452_00 check_obj
~~~

For the separate second volume, use a distinct run folder. Do not reuse any first-volume R tile outputs. The shared absolute cache may be reused.

~~~bash
mkdir other
(cd other && python ../../opposite.py && python ../../replicate.py)
mv other/Private/Roll Private/Opposite
python ../unfold.py Private/Opposite other/run/uv
python ../audit.py Private/Opposite
python ../meshpack.py pack Private/Opposite other/run/uv
~~~

To repeat ink localization, run Concord 4 (separate experiment, omitted from this preview) and set STROKE_WORK to its paired outputs, then run python ../localize.py. This uses existing ink scores and known transverse coordinates. It tests placement against the depth reference and does not infer text from newly sampled CT.

## Evidence and storage

The private evidence includes pinned SHA-256 inventories. To check a local prediction cache run verify_inputs.py with a recto_inputs.json path. A 404 for a sparse prediction block is handled using the published Zarr fill of zero. Missing CT is never scored as observed scan intensity. Reproduction depends on continued availability of the inputs. Use a new private output directory after any input change.

Within each sheet NPZ, lo is the global grid offset in Z and X. d is twice depth relative to the volume's Y origin, with minus one for missing. bits is the row-major packed explicit face mask. delta stores differences along columns of the local flat displacement, in 1/128 grid steps. meshpack.geometry decodes XYZ in native voxels and Y,X in flattened level-2 pixels. OBJ export preserves all faces. CT textures and masks cover a subset only. Use clamped UV addressing, never repeat. The partial stage directories pilot and pilot_native duplicate earlier work on R40/R41. Exclude them from every area calculation.

Use paired.csv for results. The development set is A–G. The first-volume row named new sums eight scorable upper tiles and two unavailable lower tiles. For Opposite that row sums all 16 tiles, 14 with support. It can overlap earlier study fields. All three tests share one scan and upstream models. scores_*.csv record the exploratory wider-coverage run. Only paired_*.csv enforce the common mask and midpoint crop. The rolled-up ink scores can be dominated by one labeled region.

identity.csv uses unambiguous simulated guides on seven released meshes to propose a single identity by unique plurality with at least two votes. Quads touching a guide are omitted. Count four corners within five voxels, then merge repeats of each reference winding and XZ face in audit.json. Exclusive means no second tested reference within eight voxels at any corner. This is a check against known meshes, not new papyrus area or an independent reading. The alternative split columns are exploratory only.
