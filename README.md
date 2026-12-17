# Microscope ImageProcessing

General-purpose microscopy imaging utilities -- debayering, background correction, OME-TIFF I/O, Z-stack projections, and focus metrics.

> **Part of the [QPSC (QuPath Scope Control)](https://github.com/uw-loci/qupath-extension-qpsc) system.**
> For complete installation and setup instructions, see the [QPSC Installation Guide](https://github.com/uw-loci/qupath-extension-qpsc/blob/main/documentation/INSTALLATION.md).
>
> This package was extracted from `ppm_library` to provide modality-independent imaging
> utilities that can be shared across microscopy packages without pulling in PPM-specific
> dependencies.

## Features

- **Debayering**: CPU-based Bayer pattern demosaicing (RGGB, GRBG, GBRG, BGGR), with optional GPU acceleration via CuPy
- **Background Correction**: Flat-field correction and background color estimation using histogram mode analysis
- **OME-TIFF I/O**: Standards-compliant OME-TIFF writing with resolution metadata
- **Z-stack Projections**: Max, min, mean, sum, standard deviation, and extended depth of field (EDF) projections for Z-stack reduction
- **Per-Pixel Sharpness Maps**: Local focus measurement at each pixel (Tenengrad, modified Laplacian, variance) for EDF fusion and tilt diagnosis
- **Focus Metrics**: Autofocus quality metrics and tissue detection

## Installation

**Requirements:**
- Python 3.10 or later
- pip (Python package installer)
- Git (for `pip install git+https://...` commands)

### Quick Install (from GitHub)

```bash
pip install git+https://github.com/uw-loci/microscope_imageprocessing.git
```

### With GPU Support (optional)

```bash
pip install "microscope-imageprocessing[gpu] @ git+https://github.com/uw-loci/microscope_imageprocessing.git"
```

This installs CuPy for GPU-accelerated debayering.

### Development Install (editable mode)

```bash
git clone https://github.com/uw-loci/microscope_imageprocessing.git
cd microscope_imageprocessing
pip install -e ".[dev]"
```

## Quick Start

### Debayering

```python
from microscope_imageprocessing import CPUDebayer

# Create debayerer for your camera's Bayer pattern
debayer = CPUDebayer(pattern='RGGB')

# Convert raw Bayer image to RGB
rgb_image = debayer.debayer(bayer_image)
```

### Flat-Field Profiles (BaSiC)

A PMT or laser scanner shades its field, but an empty field reads only the detector offset, so there
is no background image to divide by. `fit_profile` estimates the shading from the tiles instead,
using a NumPy port of [BaSiCPy](https://github.com/peng-lab/BaSiCPy)'s fit (Peng et al. 2017,
[doi:10.1038/ncomms14836](https://doi.org/10.1038/ncomms14836)).

```python
from microscope_imageprocessing.correction import FlatfieldProfile, fit_profile, read_tile_planes

planes = read_tile_planes("tiles/", channel=0)   # QPSC tiles or MicroManager folders
profile = fit_profile(planes)                    # offset estimated from the darkest tiles
profile.save("profiles/shg_top_10x")

profile = FlatfieldProfile.load("profiles/shg_top_10x")
corrected, clipped_pixels = profile.apply(raw_plane)
```

`save` writes `flatfield.tif`, `profile.yml` and `flatfield_preview.png`, a color picture of the fitted shading for a quick visual check.

From the command line: `python -m microscope_imageprocessing.correction.flatfield tiles/ profiles/shg_top_10x --channel 0`.

- The correction is `(raw - offset) / flatfield + offset`, so the background keeps its value.
- Apply it to each raw plane, before averaging, projecting, flipping or rotating.
- Fit on raw planes or averaged frames, never on max, sum or EDF projections.
- Fit at least 40 tiles with tissue in them. On the OWS3 SHG run, 20 usually came out nearly flat with no error, 40 stayed within 0.033 rms of a fit to 250, and 125 within 0.024.
- For an acquisition, `load_profile_set` reads a folder holding one profile for every image, one per `<channel id>/` subfolder, or both.
- A profile belongs to a detector, objective, zoom and channel, so it also corrects data it cannot be
  fitted from, such as a single-position Z-stack or time-lapse.
- It makes intensity even. It does not improve signal to noise: the dim corners carry more noise after
  correction.
- Confluent tissue has no empty field to read the offset from; pass a measured `offset=` (`--offset` on the command line). A fit reaching below 0.1 of the mean is refused, because the usual cause is an offset read from tissue, and a profile at or below zero anywhere cannot be built or loaded.

### Consensus Background (several positions)

A background taken at one spot on a dirty slide carries that spot's dust or fibers into every tile it corrects. Take the same background at several nearby positions and combine them: debris on the slide sits somewhere else in each frame and drops out of the per-pixel median, while dust on the optics or the sensor is in every frame (and every tile), so it stays.

```python
from microscope_imageprocessing.correction import consensus_background, find_outliers

result = consensus_background(frames)          # frames: same-shape arrays, one per position
bad = find_outliers(result.deviations)         # positions that landed on tissue or the label
background = result.image                      # same dtype as the frames
```

`grid_offsets(n, spacing_um)` gives the stage offsets for 5 (the spot and its four neighbors) or 9 (a 3 x 3 grid) positions, `clip_offsets` keeps those inside the stage limits, and `scale_to_exposure` brings a frame taken at a slightly different exposure to the reference one. Not to be confused with the BaSiC profiles above, which fit the shading from acquired tiles when there is no empty-field image at all.

### Background Correction

```python
from microscope_imageprocessing import BackgroundCorrectionUtils

# Estimate background color from histogram mode
bg_color, confidence = BackgroundCorrectionUtils.calculate_background_color_from_mode(image)

# Apply flat-field correction with a background (empty-field) image
corrected = BackgroundCorrectionUtils.apply_flat_field_correction(
    raw_image, background_image, scaling_factor=1.0, method="divide"
)
```

The methods are `divide` and `none` (`BACKGROUND_CORRECTION_METHODS`); any other name raises
`ValueError` listing the valid ones. `none` returns the image unchanged, for a run that is meant to
save raw tiles. `divide` computes `raw * mean(background) / background * scaling_factor`, clipped to
the range of the input type: the image is divided by the empty-field image and keeps its overall
brightness.

The usual full correction is `(raw - dark) / (flat - dark)` (Model 2014 for fluorescence; Marty 2007
for brightfield, where the image is divided by the blank field, not reduced by it). `divide` is the
flat half and takes no dark term. The dark half is in the flat-field profiles above, which apply
`(raw - offset) / flatfield + offset`. An earlier `subtract` method was removed: it returned the image
unchanged, and subtracting a lit background frame is neither half.
`microscope_command_server` refuses that name before an acquisition starts, so update the two
packages together.

- Model MA (2014). Intensity calibration and flat-field correction for fluorescence microscopes.
  *Current Protocols in Cytometry* 68. doi:10.1002/0471142956.cy1014s68
- Marty GD (2007). Blank-field correction for achieving a uniform white background in brightfield
  digital photomicrographs. *BioTechniques* 42(6):716-720. doi:10.2144/000112488

### OME-TIFF Writing

```python
from microscope_imageprocessing import ome_tiff_writer

# Write image with pixel size metadata
ome_tiff_writer(
    filename="output.ome.tif",
    pixel_size_um=0.325,
    data=image_array,
    compression="lzw",
)

# Declare how a channel's values may be combined. Averaging is right for
# continuous data and meaningless for label maps, object ids and angles --
# meaningless in the silent way, since the result is still a valid image.
# Absent metadata means LINEAR, which describes all pre-existing data.
from microscope_imageprocessing.io import channel_handling, RESAMPLE_ANGULAR_180
from microscope_imageprocessing.io.ome_writer import StackWriter
import numpy as np

writer = StackWriter(
    "orientation.ome.tif",
    size_t=1, size_z=1, size_c=1, size_y=512, size_x=512,
    dtype=np.dtype("float32"),
    pixel_size_um=0.325,
    channel_names=["Slow Axis Orientation (rad, axial)"],
    map_annotations=channel_handling(
        RESAMPLE_ANGULAR_180,
        reason="Axial angle: 0 and 180 degrees are the same direction",
        period=18000,  # stored counts spanning 0..180 degrees
    ),
    granularity="single",
)
try:
    writer.write_frame(orientation_rad, t=0, z=0, c=0)
finally:
    writer.close()
```

### Z-stack Projections

```python
from microscope_imageprocessing.zstack import (
    max_intensity_projection,
    mean_projection,
    extended_depth_of_field,
    focus_height_map,
    get_projection,
    make_edf_projection,
    generate_z_offsets,
)

# Maximum intensity projection (fluorescence/SHG)
mip = max_intensity_projection(z_stack_list)

# Mean projection (noise reduction)
avg = mean_projection(z_stack_list)

# Extended depth of field: fuse Z-stack by selecting sharpest plane per pixel
# Use for brightfield and tilted samples where no single plane is in focus everywhere
edf_fused = extended_depth_of_field(z_stack_list)

# Get the per-pixel focal plane index (useful for diagnosing sample tilt)
height_map = focus_height_map(z_stack_list)

# Get projection by name (useful for config-driven pipelines)
proj = get_projection("edf")  # or "max", "min", "mean", etc.
result = proj(z_stack_list)

# Build an EDF projection with custom settings (for registry-driven config).
# The defaults (tenengrad, window=9, index_smooth=5) are reasoned starting
# points, NOT measured optima -- window scales with pixel size and camera
# noise, so tune it: raise it if the fused output looks blocky or speckled,
# lower it if in-focus boundaries look smeared. Raise index_smooth for a
# tilted but flat sample; lower it (or 0) where focus genuinely steps, since
# a large median bridges the step and picks a plane sharp on neither side.
custom_edf = make_edf_projection(metric="variance", window=5, index_smooth=0)
result = custom_edf(z_stack_list)

# Generate Z offsets for acquisition
offsets = generate_z_offsets(z_range_um=8.0, z_step_um=2.0)
# -> [-4.0, -2.0, 0.0, 2.0, 4.0]  (total range, not plane count)
```

### Per-Pixel Sharpness Maps

```python
from microscope_imageprocessing.focus.sharpness_maps import (
    tenengrad_map,
    modified_laplacian_map,
    variance_map,
    resolve_sharpness_map,
)

# Compute per-pixel sharpness using different metrics
# All three return a 2D float array (H, W) of the same shape as the input
tenengrad = tenengrad_map(image)     # Best for edge contrast (stained tissue)
laplacian = modified_laplacian_map(image)  # Sharper peaks in Z, more noise-sensitive
variance = variance_map(image)       # Cheapest, forgiving of noise

# Look up sharpness map by name (used internally by extended_depth_of_field)
metric = resolve_sharpness_map("tenengrad")
```

## Module Reference

### `microscope_imageprocessing.debayering` - Bayer Demosaicing
- `CPUDebayer` - CPU-based bilinear interpolation for Bayer patterns (RGGB, GRBG, GBRG, BGGR)
- `GPUDebayer` - GPU-accelerated debayering via CuPy (requires `[gpu]` extra)

### `microscope_imageprocessing.correction` - Background Correction
- `BackgroundCorrectionUtils` - Flat-field correction and background color estimation
- `fit_profile`, `FlatfieldProfile` - Flat-field profiles fitted from the tiles themselves (BaSiC), for detectors with no usable background image
- `read_tile_planes(folder, channel=None)` - Read raw single-channel planes for a fit from QPSC or MicroManager tile folders
- `load_profile_set(folder, channels=())` - Read the profiles chosen for an acquisition, keyed by channel id (`None` for the one covering every image)
- `consensus_background(frames, method="median")`, `find_outliers(deviations)`, `grid_offsets(n, spacing_um)`, `clip_offsets(offsets, start_xy, limits)`, `scale_to_exposure(frame, exposure_ms, reference_ms, offset)` - One background from frames taken at several positions
- `estimate_offset(images)` - Detector offset from the darkest images (used by `fit_profile` when no `offset=` is given)

### `microscope_imageprocessing.io` - Image I/O
- `ome_tiff_writer()` - Write OME-TIFF files with pixel size and resolution metadata
- `StackWriter` - Lower-level OME-TIFF writer for frame-by-frame output. Supports optional `map_annotations` dict for embedding arbitrary key/value metadata (emitted as OME MapAnnotations). Pass `pixel_size_um=None` when the scale is unknown: the file then has no physical pixel size and no resolution tags, rather than a made-up value
- **Channel Resampling Policies** - Declare how channels may be combined (averaged) by downstream processing:
  - `channel_handling(policy, reason=None, period=None)` - Build annotation entries declaring channel resampling rules; merge result into `map_annotations`. For angular policies (`RESAMPLE_ANGULAR_180`, `RESAMPLE_ANGULAR_360`), `period` is required: the stored count value spanning one full cycle (e.g., 18000 for counts 0..18000 spanning 0..180 degrees).
  - `resample_policy(annotations)` - Query the declared policy (defaults to `RESAMPLE_LINEAR` when absent)
  - `resample_period(annotations)` - Query the period from annotations, or None if not declared. Required to average angular data; readers missing the period must fall back to nearest-neighbour.
  - `may_combine(annotations)` - Check whether averaging, interpolating, or blending is permitted (True only for LINEAR)
  - `RESAMPLE_LINEAR` - Values may be averaged and interpolated (default for all existing data)
  - `RESAMPLE_NEAREST` - Values must be selected, never combined (labels, IDs)
  - `RESAMPLE_ANGULAR_180` - Axial angle; combine only via sin(2t)/cos(2t) mathematics (requires period)
  - `RESAMPLE_ANGULAR_360` - Directional angle; combine only via sin(t)/cos(t) mathematics (requires period)

  **The contract is fail-safe: only the literal `linear` authorises combining values.**
  Any other policy -- including one a future writer adds that today's reader has never
  heard of -- is treated as non-combinable. An unrecognised policy therefore degrades to
  preserving the data rather than to silently destroying it, which is the whole reason
  this is a declared vocabulary rather than a boolean.

### `microscope_imageprocessing.zstack` - Z-stack Projections
- `max_intensity_projection()` - Maximum intensity (fluorescence, SHG)
- `min_intensity_projection()` - Minimum intensity (absorption/transmitted light)
- `mean_projection()` - Mean across Z planes (noise reduction)
- `sum_projection()` - Sum with overflow protection
- `std_projection()` - Standard deviation
- `extended_depth_of_field(stack, metric, ...)` - Focus-aware fusion: select sharpest plane per pixel
- `focus_height_map(stack, metric, ...)` - Per-pixel index of sharpest plane (diagnose tilt)
- `get_projection(name)` - Look up projection function by name string (supports "max", "min", "mean", "sum", "std", "edf")
- `make_edf_projection(metric, window, index_smooth)` - Build a registry-shaped EDF projection with custom settings (for config-driven pipelines with non-default parameters)
- `generate_z_offsets(z_range_um, z_step_um)` - Compute symmetric Z offsets spanning the TOTAL range (so 8.0 gives +/-4.0)

### `microscope_imageprocessing.focus` - Focus Metrics and Autofocus Strategies
- `worst_channel_saturation_fraction()` - Measure pixel saturation (0-1) in the worst channel; used by AF auto-exposure control to prevent metric inversion from clipping
- `to_gray(image, reduction="equal_mean")` - Reduce multi-channel image to grayscale. Default `reduction="equal_mean"` averages all channels. Use `reduction="green"` (opt-in) to extract the green plane alone, which better distinguishes stained tissue from achromatic debris like dust or fibres.
- `resolve_metric(name, reduction="equal_mean")` - Look up a focus metric by name, with optional channel reduction strategy (same options as `to_gray()`)
- **Plane Detection** - Distinguish sample from debris when selecting a focus plane:
  - `detect_focus_plane(zs, profiles, ...)` - Find the Z where the sample is, by measuring where sharpness concentrates (not how much). Returns `PlaneResult` with the best Z or rejection reason. Calibrated for 8×8 block grids; rejects fields where only debris is sharp.
  - `block_focus_profile(image, grid)` - Compute per-block focus metric: mean squared gradient for each grid cell (default 8×8). Returns grid×grid array used as input to `detect_focus_plane()`.
  - `PlaneResult` - Dataclass holding the detected plane Z, block agreement count and dispersion (spread), and rejection details if no plane was accepted.
- **Autofocus Strategies** (`DenseTextureStrategy`, `SparseSignalStrategy`, `DarkFieldStrategy`, `DenseFluorescenceStrategy`, `ManualOnlyStrategy`) - Per-sample-regime focus quality metrics with configurable saturation tolerances:
  - `saturation_acceptable(image)` - Check if image brightness is within strategy's saturation tolerance before trusting focus metrics
  - `saturation_threshold` - Configurable per-strategy: dense tissue/fluorescence ≈10%, sparse signal/dark-field ≈3% (tighter because signal clips in fewer pixels)
  - Other validation methods: `brightness_acceptable()`, `is_valid()`
  - **YAML validity_check override** - When a YAML strategy config declares `validity_check`, it becomes authoritative and overrides the strategy class's built-in check. This allows YAML to customize which frame-quality test actually runs for a given strategy (e.g., using `chroma_deviation` in place of the default check). Parameters are passed via `validity_params` dict in the same YAML config block.

### `microscope_imageprocessing.focus.validity` - Validity Checks for Frame Quality
Frame validity checks decide whether a frame is suitable for use — all are registered in a manifest and can be configured via YAML parameters. Available checks:
- `texture_and_area` - Gradient texture AND tissue-area fraction. Note both are measured on a PER-FRAME min/max normalised image, so the area term saturates near 1.0 on any unimodal field and rarely rejects on its own
- `bright_spot_count` - Counts isolated bright regions (nuclei, beads, or out-of-focus particles)
- `total_gradient_energy` - Measures whole-FOV gradient magnitude above a floor
- `chroma_deviation` - Detects stained material via color (not focus). Unlike sharpness-based checks, this survives defocus: colour survives blur while spatial structure does not. Use where the frame may be out of focus (e.g., approach scans deciding "is there anything worth focusing on?"). Requires RGB input; returns False on monochrome.
  - Parameters: `min_chroma` (8-bit distance from neutral; default 28.0, measured from a tissue/blank pair; blank glass carries an illumination cast, so the bar is not near zero), `chroma_area_threshold` (fraction of pixels), `saturation_ceiling` (exclude clipped pixels)
- `always_false` - Always rejects. Used by the `manual_only` strategy so the workflow's `on_failure=MANUAL` handler always reaches the manual-focus dialog

`chroma_deviation` alone accepts an optional `white_reference` (a collected flat field); it divides by it first, removing the illumination's own colour cast and vignetting, both of which otherwise contribute chroma that is not the sample's.

### `microscope_imageprocessing.focus.sharpness_maps` - Per-Pixel Sharpness Maps
- `tenengrad_map(image, window)` - Squared gradient magnitude; best for edge contrast
- `modified_laplacian_map(image, window)` - Modified Laplacian (Nayar and Nakagawa); sharper Z peaks, noise-sensitive
- `variance_map(image, window)` - Local variance; cheapest, most forgiving
- `resolve_sharpness_map(name)` - Look up map function by canonical name
- `list_sharpness_map_names()` - Available sharpness map names

## Dependency Chain

This package sits at the base of the QPSC Python dependency chain:

```
microscope_imageprocessing   (standalone - no hardware or modality deps)
        |
        +-- ppm_library            (adds PPM-specific analysis)
        +-- microscope_control     (adds hardware abstraction via Pycromanager)
        |
        +-- microscope_command_server  (orchestration server)
                depends on: microscope_imageprocessing (required)
                            microscope_control (required)
                            ppm_library (optional, for PPM modality)
```

## Testing

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with coverage
pytest --cov=microscope_imageprocessing --cov-report=html
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Authors

- Mike Nelson (msnelson8@wisc.edu)

## AI-Assisted Development

This project was developed with assistance from [Claude](https://claude.ai) (Anthropic). Claude was used as a development tool for code generation, architecture design, debugging, and documentation throughout the project.
