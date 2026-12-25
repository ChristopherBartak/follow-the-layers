# Follow the Layers 6 · Selective surface repair

Inspect possible sheet switches in carbonized papyrus. Starting from surface predictions and sparse guide points, this CPU tool proposes local changes to a calibrated trace. You can accept or reject each change in a local browser and export a new tifxyz surface. It does not read ink or modify the original mesh.

Version 5 proposed new depths even when the change introduced a sharp jump. Version 6 accepts a connected edit automatically only when it reduces both the jump count and a local slope penalty. A smooth trace can still follow the wrong winding. Treat every export as a candidate for inspection.

## Two examples on PHerc. 139

On tile R31, the previous repair helped W44 but damaged W39. The new rule kept the W44 gain and reversed the W39 regression. The table counts depth errors over eight working voxels on the same covered points before export masking. Lower is better.

| Winding | Covered | Calibration alone | V5 repair | V6 selective repair |
|---|---:|---:|---:|---:|
| W44 | 18,280 | 1,692 | 601 | 601 |
| W39 | 18,268 | 1,877 | 2,413 | 1,626 |

These are selected development examples. Nine simulated guide points per winding came from published meshes and were excluded from scoring. Nearby points are correlated. No independent human validation or new readable text is claimed.

## Run on Linux

Use Python 3.12, g++ with C++17 and a fresh shell in the repository root. Keep the same shell through the following steps. Build and write outputs in a private scratch directory.

~~~bash
export SRC="$PWD"
export PYTHONPATH="$SRC/Guard:$SRC/Roll:$SRC/Stack"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(mktemp -d)"
echo "$PWD"
python -m venv env
source env/bin/activate
python -m pip install -r "$SRC/Stack/requirements.txt"
python "$SRC/Roll/test_roll.py"
python "$SRC/Stack/test_stack.py"
python "$SRC/Guard/test_guard.py"
~~~

Read the [archive terms](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and [PHerc. 139 catalog](https://scrollprize.org/data_browser/PHerc0139) before downloading. These commands fetch prediction blocks and reference surfaces. No CT is needed for this depth-only replay.

~~~bash
export ROLL_CACHE="$PWD/cache" STACK_CACHE="$PWD/cache" STACK_EXTRA="$PWD/cache"
python "$SRC/Guard/operate.py" --demo 44 --fetch --out W44
python "$SRC/Guard/operate.py" --demo 39 --fetch --out W39
python "$SRC/Guard/score_demo.py"
~~~

Open W44/Review.html or W39/Review.html locally. On W39, try reversing a rejected edit and check the depth profile. Follow the [review and export guide](Guard/README.md) to save your choices, inspect aligned CT on your own crop or rerun the additional evaluation.

## How often does it help?

On six additional PHerc. 139 fields, calibration alone produced 86,721 major errors on 402,164 covered positions. V5 produced 88,919 and V6 produced 86,680. All 41 changed positions relative to calibration were in one field. The modest aggregate improvement matters when interpreting the selected examples. Some earlier development fields favored V5.

This preview focuses on selective repair. The original [V5 reconstruction tools](Roll/README.md) remain available. Separate comparison experiments, source scans, private evidence, model weights and third-party builds are excluded. [Report a test](TESTING.md) with failures as well as successes.

## Credits and terms

Developed and tested with OpenAI ChatGPT under human direction. Project code uses the [MIT license](LICENSE). Data and third-party software retain their own terms. Credit Biblioteca Nazionale di Napoli, the Vesuvius Challenge and the original scan, prediction, segmentation, mesh and annotation teams. Do not post restricted imagery or private outputs in issues.
