# Goldens: the recorded answers of a released version

`goldens.npz` holds the output of 41 public functions of microscope_imageprocessing on fixed inputs,
recorded from v0.5.0 (commit 90eb71d) with the verify-by-oracle skill's `oracle.py capture`;
`manifest.json` records the commit, the library versions, the seed, the sha256 of every
output and the comparison rule each one is judged by. `tests/test_goldens.py` replays the
current code against them on every test run, so a change that moves a number users rely
on fails there with the first differing element located, whether or not any other test
noticed.

## Files

| File | What it is |
|---|---|
| `cases.py` | the inputs (built from `SEED` or from nothing on disk: every image, mosaic, Z-stack and focus traverse is synthetic) and one `case_<name>()` per output; `RULES` holds the comparison rule and its reason, `LABELS` names the elements of the short vectors |
| `compare.py` | the three comparison rules (exact, tolerance, angle on the circle); identical in ppm_library, polscope_library and microscope_imageprocessing, kept in sync by hand |
| `refresh.py` | the only way `goldens.npz` and `manifest.json` change; see below |
| `goldens.npz`, `manifest.json` | the recorded outputs and their record |

## Rules

Every output starts at `exact`. Integer, boolean and label outputs, masks, histogram counts
and I/O round trips stay exact: the same code on the same input gives the same bits, and a
difference is a change. A tolerance or an angle rule is a claim that the two versions may
differ by that much for a named cause, and `RULES` in `cases.py` carries the cause beside the
number. The causes used here, and how the bands were chosen:

| Functions | Rule | Cause |
|---|---|---|
| `CPUDebayer.debayer` (four patterns, uint16 and uint8), `apply_flat_field_correction` (divide, subtract, a `(C, H, W)` background), `calculate_background_color_from_mode`, `FlatfieldProfile.apply` and its clipped count, `estimate_offset`, the max/min/sum/mean/std projections, `extended_depth_of_field` (fused image and height map, three sharpness metrics, with and without index smoothing), `generate_z_offsets`, `to_gray` (equal mean, green, BGRA), `ome_tiff_writer` round trips (uint16 gray, uint8 RGB, pixel values), `StackWriter` round trip (T=2, Z=3, C=2 written out of order) | exact | integer or boolean outputs, or float results of a fixed sequence of elementwise IEEE operations |
| the ten focus metrics on an RGB frame (equal-mean and green reductions), `tenengrad_map`, `modified_laplacian_map`, `variance_map`, the four validity checks, `block_focus_profile`, `detect_focus_plane` | tolerance `atol 1e-9, rtol 1e-12` | reductions over thousands of elements and scipy window filters: summation order follows the SIMD width and the numpy/scipy build in the last bits (tolerance guide: 1e-15 to 1e-12 relative per reduction) |
| `ome_tiff_writer` resolution tags, compared as pixels per centimeter | tolerance `rtol 1e-5` | tifffile approximates 1/pixel_size by a rational whose choice changed between versions: 2026.1.28 wrote 4294967295/139586 and 2026.3.3 wrote 400000/13 for 0.325 um, 3.1e-6 apart; found by the first CI run (2026-11-26), where the stored rational was compared exactly and failed |
| `fit_profile` (the fitted flat-field) | tolerance `atol 1e-6, rtol 1e-5` | an iterative DCT/SVD decomposition in float32 (scipy.fft, LAPACK) over hundreds of iterations; float32 epsilon is 1.2e-7 per operation |

Measured on 2026-11-26 (WSL2, x86_64, Python 3.12.3, numpy 2.3.5, scipy 1.17.0): a second
run and a run with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` reproduced every golden to the
bit, so the bands above allow for other machines and library versions. GitHub Actions on Python
3.10 to 3.12 (numpy 2.2.6 to 2.5.5, tifffile 2025.5.10 to 2026.11.16) reproduced every golden
except the stored resolution rational, whose rule is the one measured band in this table. Run `pytest -s tests/test_goldens.py` to
print the largest difference every tolerance and angle case actually saw.

## When the replay fails

The current code gives a different answer than v0.5.0 (commit 90eb71d) did. Decide which it is:

- **A bug.** Fix the code. The golden stays.
- **An intended change** (a new algorithm, a corrected formula, a changed default). Record it
  in the changelog or the issue that describes the new behavior, then refresh (below) with
  that entry as the reason.

Never widen a rule, drop a case or refresh the goldens to make the replay pass. A widened
tolerance needs a measured cause written into `RULES`; the skill's `weakened_asserts.py`
reports every widening in a push range, and the reason beside it is what makes it fine.

## Refreshing

```bash
python3 tests/goldens/refresh.py --reason "<version>: <what changed and where it is documented>"
```

`refresh.py` runs every case with `oracle.py capture` from
`~/.claude/skills/verify-by-oracle/scripts/oracle.py` (pass `--oracle` or set `ORACLE_PY`
for another location), packs the results and writes the reason, commit and versions into
`manifest.json`. It refuses a tree with uncommitted changes to tracked files, because a
golden has to name the commit it came from: commit the code change first, refresh, then
commit the goldens with the same reason in the commit message. A commit that touches
`goldens.npz` without saying why in its message is a finding, not a refresh.

`--rules-only` rewrites the rules in `manifest.json` from `cases.RULES` without touching
the arrays, for a change to a rule that is not a change to the code; it still takes a
`--reason`.

Adding a case: write `case_<name>()` and its rule, commit, run `refresh.py` with the reason
"new case <name>", and check in the diff that only the new array was added (the sha256 of
every other case in `manifest.json` is unchanged).
