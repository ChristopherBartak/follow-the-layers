# Follow the Layers 7 · Guided CT tracing

Pick points on one papyrus winding in a local browser, trace the sheet through a small CT crop and export candidate surfaces for inspection. This research preview estimates depth from nearby layers and checks local CT signal. It can miss a sheet or follow the wrong one. It does not transcribe ink.

For the older reversible edit viewer, use the [Version 6 instructions](VERSION6.md). The two tools use different guide coordinates.

## Try Field G

Start in the repository root on Linux with Python 3.12 and g++ with C++17. Keep this shell open. The first test is offline after installation.

~~~bash
export SRC="$PWD"
export PYTHONPATH="$SRC/Consensus:$SRC/Guard:$SRC/Roll:$SRC/Stack"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(mktemp -d)"
echo "$PWD"
python -m venv env
source env/bin/activate
python -m pip install -r "$SRC/Stack/requirements.txt"
python "$SRC/Consensus/test_local.py"
~~~

Review the [PHerc. 139 notices](https://scrollprize.org/data_browser/PHerc0139) and [archive terms](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) first. The next command downloads CT and prediction blocks for a single-source experiment.

~~~bash
export STACK_CACHE="$PWD/cache" STACK_EXTRA="$PWD/cache" ROLL_CACHE="$PWD/cache"
python "$SRC/Consensus/layers.py" prepare --demo G_run
echo "$PWD/G_run/Pick.html"
~~~

Open the printed file in your browser. Move through the rows and mark one winding at several well-separated positions. Aim for a 3 × 3 pattern across rows and columns. Click **Save guides**. Move guides07.json from Downloads into the working directory containing G_run.

~~~bash
python "$SRC/Consensus/layers.py" trace G_run guides07.json my_trace
~~~

Inspect record.json for warnings. Compare trace.tifxyz with v6.tifxyz and repair.tifxyz. Check page 7 of each 13-page depth stack with its valid mask. Verify continuity against the source CT before accepting a surface. [Custom inputs and output formats](Consensus/README.md) · [Report a test](TESTING.md)

## What changed in the evaluation?

The paired research experiment used local ScrollFiesta and Follow the Layers candidates with the same sparse, mesh-derived guides. The public Field G demo runs the local forest alone. Manual guide choices will give different results. The V6 combined baseline below includes experimental gap filling beyond the standalone V6 reviewer.

| Region and method | Covered | Within 5 voxels | Over 8 voxels |
|---|---:|---:|---:|
| G, development, V6 combined | 6,463 | 4,897 | 944 |
| G, development, V7 combined | 6,021 | 5,739 | 75 |
| I–M, V6 combined | 18,133 | 17,244 | 290 |
| I–M, V7 forest only | 18,979 | 18,567 | 114 |
| I–M, V7 ScrollFiesta only | 19,142 | 18,804 | 71 |
| I–M, V7 combined | 19,099 | 18,741 | 71 |

Counts follow export masking. Uncovered positions contribute neither hits nor major deviations. Field G lost coverage. On five additional fields I–M, 20,075 positions were scored after excluding guide sites. On the 17,674 covered by both combined methods, major deviations fell from 235 to 38. ScrollFiesta alone with V7 processing had more hits than the combination. In M one winding gained 22 major deviations. A smooth wrong trace can survive the checks.

These are correlated samples from one scan. The published surfaces informed crop selection, guides and evaluation. The figures do not establish physical sheet identity, legibility, independent user validation or superiority over a complete external pipeline. This preview includes the tracing tools. The full research harness, benchmark panels and private inputs are separate.

## Credits

Developed with OpenAI ChatGPT under human direction. [MIT](LICENSE) covers project code. Scans, models and third-party software retain their own terms. Credit Biblioteca Nazionale di Napoli, Vesuvius Challenge, scanning, prediction, tracing and mesh teams, M7 contributors, Ben Kyles and ScrollFiesta contributors. Keep restricted data out of public issues.
