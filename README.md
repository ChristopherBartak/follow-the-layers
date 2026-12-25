# Follow the Layers 8 · Local tracing studio

Place guide points on a CT section, compare traces at the same location and export separate candidate surfaces. The studio runs locally. V7 is the default trace, V8 is experimental and V6 provides a baseline. The tool does not modify a live volume or identify text.

## Start on Linux

Use Python 3.12, g++ with C++17 and a desktop browser. Review the [PHerc. 139 notice](https://scrollprize.org/data_browser/PHerc0139) and [archive terms](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) before downloading. From the repository root run the following in one shell. The demo retrieves PHerc. 139 CT and surface predictions. The first launch also compiles a local extractor.

~~~bash
export SRC="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(mktemp -d)"
python -m venv env
source env/bin/activate
python -m pip install -r "$SRC/Stack/requirements.txt"
export ROLL_CACHE="$PWD/cache" STACK_CACHE="$PWD/cache" STACK_EXTRA="$PWD/cache"
python "$SRC/Studio/studio.py" --demo
~~~

Open the printed loopback address on the same computer. Start near the dashed line. Click a visible sheet, then follow that winding across several rows. Try nine well-spaced points. Suggested positions still need your judgment about which depth to mark. Skip ambiguous locations. A click in the same grid cell replaces the earlier point.

Toggle traces and click the projections to inspect disagreement against CT. Export to a ZIP and check page 7 of each 13-page axial stack with its valid mask. Missing surfaces have no supported export. Verify the native XYZ frame and continuity before merging. Keep downloaded data, imagery and derived surfaces private. Stop with Ctrl+C.

To open an existing [V7 prepared crop](VERSION7.md) containing input.npz, substitute this command with your own folder path.

~~~bash
python "$SRC/Studio/studio.py" --input /path/to/G_run
~~~

## Why V7 remains the default

Internal comparisons used the same forest candidates, up to nine simulated guides per winding and a common export rule. All possible guide positions were excluded. Hits fall within five working depth voxels of a published surface. Major deviations exceed eight. Missing estimates earn no hits.

| Test | Method | Covered | Hits | Major deviations |
|---|---|---:|---:|---:|
| 20 PHerc. 139 fields | V7 | 95,199 | 92,697 | 619 |
| 20 PHerc. 139 fields | V8 | 94,998 | 92,861 | 448 |
| 23 sites on six other papyri | V7 | 17,154 | 15,281 | 1,371 |
| 23 sites on six other papyri | V8 | 16,927 | 14,942 | 1,347 |

On PHerc. 139, V8 gained 164 hits across 99,937 eligible positions. Major deviations on shared coverage fell from 457 to 435. On the other papyri V8 lost 339 hits across 17,697 eligible positions and shared-coverage major deviations rose from 1,172 to 1,198. Always inspect missing coverage alongside disagreements.

Published meshes informed site selection, guides and evaluation. Positions are spatially correlated. These results cannot establish independent user performance or new readable text. This preview contains the studio and local tracing methods. The long-strip research, benchmark data and scan viewers are separate.

## Feedback and credits

[Report a test](TESTING.md) with the guide count, time spent, skipped suggestions and edits you would reverse. Avoid restricted attachments. Earlier workflows remain available for [V7 tracing](VERSION7.md) and [V6 repair](VERSION6.md).

Software, research and documentation developed with OpenAI ChatGPT under human direction. [MIT](LICENSE) covers project code. Other data and software retain their own terms. Credit Biblioteca Nazionale di Napoli, collection custodians, Vesuvius Challenge, acquisition, mesh, prediction and annotation teams, M7 contributors, Ben Kyles and ScrollFiesta contributors.
