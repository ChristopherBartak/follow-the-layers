# Multi-sheet extraction and CT unfolding

This CPU solver extracts multiple layers together in a rectangular region of PHerc. 139. It receives only the published recto prediction blocks at inference. No click, reference mesh, annotation or preassigned winding is needed for the initial extraction. It produces anonymous components. Use an observed point to identify one of them. Validate the result in the raw CT before use. A component can still move between sheets.

Read the [archive license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and [PHerc. 139 notice](https://scrollprize.org/data_browser/PHerc0139) first. Credit the curators at the Biblioteca Nazionale di Napoli, the original scan, prediction, segmentation and annotation teams and the Vesuvius Challenge. Software developed and tested with AI assistance. These experiments have no organizer endorsement.

## Start on Linux

Use Python 3.12, g++ with C++17, a clean copy of Source, 4 GB of available memory and 4 GB of working space. Use a fresh private output directory per experiment. The common input manifest in ../Relay supplies archive paths. Install dependencies in your preferred virtual environment. Run these commands from Stack.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install -r requirements.txt
python test_stack.py
export STACK_CACHE="$PWD/cache"
mkdir first
(cd first && python ../pipeline.py --site A --fetch)
~~~

This compiles forest.cpp locally, verifies 90 blocks and writes stackA2.npz plus the four largest proposed surfaces into first/surfaces. Each folder contains native x.tif, y.tif, z.tif and meta.json. The source scan is 20260102150214 at 2.399 µm. Invalid coordinates are −1. The grid spacing is 16 native voxels, with scale 1/16. The surface NPZ stores unadjusted component depths in the local 9.596 µm frame. The tifxyz export uses a refined, unfolded sampling grid. The scripts never update the original mesh. A native VC3D import has not been validated.

## Replicate the paper figures and benchmark

~~~sh
mkdir full
(cd full && python ../pipeline.py --benchmark --render --fetch)
~~~

This adds six other boxes, the comparison meshes and the CT blocks for A. All 1,036 files together are 1,150,065,646 bytes. data.json stores byte counts and digests. --check verifies only. --render by itself adds images for site A and the reference inputs needed for the comparison. During a full run, allow several minutes of computation on a single CPU plus download time. Open full/demo/Atlas.html privately. In a previous run, use the following commands in full to recompute selected results.

~~~sh
python ../measure.py A B C D E F G
python ../ct_compare.py
python ../gallery.py demo demo
~~~

To test ink placement, first run the Concord 4 experiments (separate project, omitted from this preview), including the paired fit with the default seed. From Stack, point STROKE_WORK at the resulting maps and predictions.

~~~sh
export STROKE_WORK="$(cd ../Concord/stroke_work && pwd)"
(cd full && python ../transfer4.py && python ../guides.py)
~~~

## Algorithm

The crop definitions in store4.py give XYZ origins, dimensions in Z-U-D order and the Cartesian index used as depth D. U is the other horizontal coordinate. Each horizontal and vertical position has an ordered sequence of recto ridges along D. Sample transverse positions every four level-2 voxels and retain all depth samples. Runs at or above 128 give intensity-weighted centers. Ignore runs touching the crop boundary and runs wider than 14 voxels.

The local slope at each ridge comes from opposing neighbors. Candidate links must predict each other in both directions. The ordering uses depth residuals, slope disagreement, local ambiguity and distance. Short links can cross small holes. Merge the most consistent links first. Every component tracks which transverse positions are already occupied. Reject a merge if two depths would occupy the same position. This prevents a component from containing both layers at one location. It cannot exclude all mistaken continuations. Components smaller than 2.5% of the raster are omitted. The returned maps are depth graphs, so regions folding back on the projection axis need a different crop or axis.

Mode 0 is mutual closest depth in row order with a four-voxel limit. Mode 3 applies the same rule in increasing depth discrepancy order. Both use the same collision exclusion. Mode 2 is the proposed method. All keep their observed cells in the raw benchmark. Refined exports additionally diffuse across holes out to four grid steps, smooth the result and shift by two depth voxels with sign chosen by crop side. This empirical correction came from A and should not be generalized to arbitrary scans. The cautious comparison retains only supported cells with limited local variation.

For unwrapping, flatten.py estimates the intrinsic metric of the fitted graph, fits a planar deformation with local rotations and solves two Poisson equations per iteration. It rejects inverted grid cells before resampling. Values outside the supported domain remain missing. The 13 intensity planes use trilinear interpolation along local surface normals. Each preview depth has its own percentile stretch. The NPZ files preserve uint8 measurements and a validity mask. The displayed physical area counts valid unfolded pixels at the output scale. It does not prove every pixel is correctly assigned.

## Evaluation boundaries

A was used to inspect development results. B–E are additional spatial tests. F and G were added after inspecting B–E and use the same scan. They test local transfer. The guides experiment was designed after seeing errors. The mesh references are fallible and may share training data with the prediction model. The scripts compare to explicit algorithmic baselines and make no claim of outperforming the competition's best entries.

Each center query selects the closest eligible component within six depth voxels of one reference point. Refused queries receive zero coverage. The primary hit rate counts all available reference positions, including misses, and asks for agreement within five depth voxels. The all-seed sensitivity repeats each query at the nine quarter-grid positions. Those scores reuse target locations. Separately, guides.py takes the nine guide samples together, selects the nearest guiding click among components present at each position and omits the clicked pixels from credit. This can combine disconnected fragments. The unassisted mesh exports do not receive those nine labels.

Ink testing uses known transverse coordinates and published predictions on intact geometry. Each pooled label block gets its nearest predicted depth. For the experimental localization score, a true positive requires both annotated ink and depth error at most five voxels. All supervised weights enter the ranked list and all annotated positives remain in the recall denominator. Ties move together. This tests spatial transfer of existing ink indications. It does not train a reader on newly unfolded sheets or establish legible new writing.
