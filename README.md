# Follow the Layers • 5.1 research preview

Recover multiple sheets from PHerc. 139 recto predictions, propose depth edits and export tifxyz surfaces with a change mask. Inspect each proposal before merging. The [reconstruction guide](Roll/README.md) documents the limitations and inputs. Developed with AI assistance. MIT for project code. Third-party data and software remain under their original terms.

## What to look for

On tile R31, compare guide-based selection, depth adjustment and reassignment. Lower counts are better here. Each row uses the same covered positions across all three stages. Up to nine simulated guides per winding come from the reference mesh. The scoring mask excludes those grid locations.

| PHerc. 139 winding | Covered | Errors over 8 voxels before adjustment | After adjustment | After reassignment |
|---|---:|---:|---:|---:|
| W44 | 18,280 | 2,186 | 1,692 | 601 |
| W39 | 18,268 | 1,865 | 1,877 | 2,413 |
| All seven, W39–45 | 122,505 | 8,330 | 6,481 | 6,239 |

Most of the overall reduction came from depth adjustment. Reassignment helped W44 but worsened W39. Treat the outputs as proposals for human review. These internal results use one previously studied tile. They do not demonstrate new readable text or generalization to unfamiliar scrolls.

The software was implemented and tested with OpenAI ChatGPT under human direction. This preview focuses on reconstruction. Separate ink experiments, scans, meshes, weights and private research materials are excluded. [Report a trial](TESTING.md) to help identify cases where the tool should leave a trace alone.

## Try it on Linux

Use Python 3.12 and g++ with C++17. From this directory in a new virtual environment run the offline test first.

~~~bash
python -m pip install -r Stack/requirements.txt
export PYTHONPATH="$PWD/Roll:$PWD/Stack"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python Roll/test_roll.py
python Stack/test_stack.py
~~~

Read the [archive terms](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and [PHerc. 139 catalog](https://scrollprize.org/data_browser/PHerc0139) before downloading. Credit Biblioteca Nazionale di Napoli and the Vesuvius Challenge scan, prediction, surface and annotation teams. Run in a fresh private directory outside the repository.

~~~bash
ROOT="$PWD"
cd "$(mktemp -d)"
export STACK_CACHE="$PWD/cache" STACK_EXTRA="$PWD/cache" ROLL_CACHE="$PWD/cache"
python "$ROOT/Roll/demo.py" --fetch --out replay
python "$ROOT/Roll/compare_dec.py" --fetch
~~~

Inspect replay/R31W44 and replay/R31W39. Compare v4.tifxyz, offset.tifxyz and repair.tifxyz against the same scan. The former case improves and the latter worsens. The second command writes comparison.csv across all seven available reference windings W39–45.

## Same-region comparison

All three builders use the same prediction blocks and simulated guides. The table reports the repair stage for each builder. The denominator for hits is all 128,065 reference positions in R31 after removing guides. Major errors can only occur at covered locations, so compare coverage alongside errors.

| Builder | Covered | Within five voxels | Beyond eight voxels |
|---|---:|---:|---:|
| Mutual nearest neighbors (0) | 104,364 | 91,386 | 8,299 |
| Ordered mutual neighbors (3) | 117,909 | 104,775 | 7,276 |
| Multi-direction forest (2) | 122,505 | 110,498 | 6,239 |

The forest alone had 8,330 major errors. Offset calibration brought this to 6,481. Reassignment prevented another 242 net errors. These are internal baselines on a previously studied region. The numbers do not establish superiority to an outside mesher.

## Help test an unfamiliar patch

Please record the code version, scan, level, region, guide count and hardware. Compare the same marked start and end points across methods. Report accepted continuous area, wrong joins, review time and each edit you would reverse. Include failures and abstentions. Share only material permitted by the archive. Do not post restricted images or unpublished text in public issues.
