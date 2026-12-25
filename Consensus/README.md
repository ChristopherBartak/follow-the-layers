# Local inputs and exports

Use the shell and working directory from the [quick start](../README.md). Choose fresh output folders.

## Use your own data

Prepare a uint8 128 × 128 × 128 CT crop in ZYX order and matching 154³ binary surface predictions, with a 13-voxel halo on each side. Values 128–255 are treated as active. Supply the origin of the CT crop in working-level XYZ, the integral conversion factor to native coordinates and the locally correct depth axis. Layer depth must be a single-valued function of Z and the other transverse axis. NPY and cropped Zarr arrays are accepted. The CT scale matters. The brightness thresholds were developed on PHerc. 139. Matching datatype alone does not guarantee comparable signal. Do not rely on the thresholds for another scanner without checking the data.

~~~bash
python "$SRC/Consensus/layers.py" prepare --recto recto.npy --ct volume.npy --origin 3296 2048 6848 --axis y --scale 4 local_run
~~~

The JSON guide list contains [x, y, z] points in working-level world coordinates. This V7 tool and the Competitor picker use the same convention. The old Guard/operate.py used native guide coordinates. Never mix the formats. Guides snap to transverse grid nodes 2 + 4i. Up to 128 distinct guide positions can be used. The measured benchmark used at most nine.

## Read and check output

- trace.tifxyz is the main proposed surface. v6.tifxyz is the earlier baseline. repair.tifxyz retains the earlier trace except for selected changes when both projected fields agree, the proposed depth is close to their mean, and the original is farther away. A missing surface means no valid estimate survived. Coordinates are native, with −1 at missing entries.
- Each depth stack contains 13 CT planes along the chosen axis, with the surface at page seven. Inspect its paired valid mask. These are axial, not normal-direction samples. No physical surface area can be inferred from the pixel count alone.
- flags.tif encodes warnings on the 32² lattice. Additive flags 1, 2, 4, 8 and 16 indicate missing post-mask trace, deviation from V6 above five voxels, disagreement of guide fields at least three voxels, proposed repair and new coverage before masking. review.npz retains the pre-mask maps. record.json records the guides, frame, counts and a later diagnostic for guide inconsistency.
- Inspect physical continuity in the matching scan and confirm coordinate registration in the target application. The output is staged separately. No live volume is updated. Restore an earlier trace by retaining its own export.

## Start directly from ScrollFiesta

For an existing step12_final_all.obj from ScrollFiesta cube_mesh commit 2eff02240fb131f8248ebc43079235ca980cd57f, use the command below. Supply the matching 128³ CT as a ZYX uint8 NPY or Zarr crop. The OBJ must contain final triangular faces with one-based integer vertex indices and **working-level, world ZYX** vertices. This is the convention of this particular upstream export. Do not pass an arbitrary OBJ, local coordinates or native XYZ. The origin option itself is XYZ, at the same working level. Keep the physical scale, CT and depth axis consistent.

~~~bash
python "$SRC/Consensus/layers.py" prepare --sf-obj step12_final_all.obj --ct volume.npy --origin 3296 2048 6848 --axis y --scale 4 G_sf
python "$SRC/Consensus/layers.py" trace G_sf guides07.json from_sf
~~~

The first command computes connected components and projects them onto the local lattice. If a component gives incompatible intersections at one location, the rasterizer omits that estimate. Open G_sf/Pick.html to set guides first. This mode uses only ScrollFiesta candidates and CT. The two vote slots then contain the same candidate, so agreement between them has no evidentiary value. The same limitation applies in the local forest mode. The V6 result saved in a single-source run also uses only that source.

Check record.json before reviewing a trace. The experimental guide check reports a warning for fewer than four distinct taps, a line of taps or high leave-one-out discrepancies. It cannot tell which tap is wrong, and a smooth false layer can pass. There is no automatic routing in the CLI. The transfer study compares possible routing policies separately. For other scans, check the inherited depth bias in Roll/repair.py, the intensity scale in fusion.py and whether a single depth per ray is sensible.
