# Review a surface

Start with the [two demonstrations](../README.md). A review folder contains Review.html, automatic.json, edits.npz and two tifxyz exports. Preserve the original files and use fresh output paths. These examples use simulated guides and show depth profiles without CT. Teal means selected, orange means rejected. Neither indicates ground truth.

## Review and export

Open Review.html locally. Select a proposed change, inspect several rows, and try rejecting or accepting it. Restore automatic resets all choices. Save decisions downloads JSON. Place that file in the working directory under the name decisions.json and use the folder corresponding to the correct review. For example, for W44 run

~~~bash
python "$SRC/Guard/operate.py" --review W44 --decisions decisions.json --out checked44
~~~

The token binds the choices to the input. A new tifxyz export uses −1 for missing coordinates. Both ends of residual depth jumps over eight working voxels are removed, even when all edits are rejected. Inspect the result against the correct source volume before merging.

## Your own aligned crop

Use a small single-family crop whose sheets are single valued along X or Y. Supply a thresholded surface prediction in Z,Y,X order, stored as a uint8 NPY or Zarr array with active values above 127. A binary array with 0 and 1 needs conversion to 0 and 255. Optional CT must match the shape, type and frame. The entire crop is read into memory. No surface predictor is included.

Supply guides.json as a list of native XYZ triples on one winding. Set origin to the crop origin in working-level XYZ, scale to native voxels per working voxel, pitch to transverse grid spacing in working voxels, and axis to the depth direction. Avoid guides that snap to the same grid cell. For a Y-depth crop at origin zero with fourfold downsampling the command is

~~~bash
python "$SRC/Guard/operate.py" --recto recto.npy --ct ct.npy --guides guides.json --origin 0 0 0 --scale 4 --axis y --pitch 6 --out local_review
~~~

## Six additional fields

The following optional experiment downloads more data. Run with the environment from the main README in an empty working directory. It loads PHerc. 139 fields and seven published meshes. Simulated guides are excluded from scoring. The scans and context overlap development work. Use the fresh-only option because other experiments require separate research inputs.

~~~bash
python "$SRC/Guard/fresh.py" W4416 E4416 W1344 E1344 W6336 E6336
python "$SRC/Guard/evaluation.py" --fresh-only
cat Private/Guard/summary.csv
~~~

The method groups four-connected differences over 0.2 voxel. Each change must decrease both abrupt jumps and a slope penalty relative to the guide field. Smooth wrong-sheet traces can remain undetected. Always compare with calibration alone.
