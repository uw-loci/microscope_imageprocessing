"""Golden cases for microscope_imageprocessing (README.md in this folder).

Every ``case_<name>()`` builds its input from SEED, calls one public function and returns
one numpy array. RULES says how tests/test_goldens.py compares it with the recorded golden
and, when the rule is not exact, why. LABELS names the elements of the short vectors.
"""

import tempfile
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

import microscope_imageprocessing
from microscope_imageprocessing.correction import flatfield
from microscope_imageprocessing.correction.background import BackgroundCorrectionUtils
from microscope_imageprocessing.debayering.cpu import CPUDebayer
from microscope_imageprocessing.focus import metrics, planes, sharpness_maps, validity
from microscope_imageprocessing.io.ome_writer import StackWriter
from microscope_imageprocessing.io.writer import ome_tiff_writer
from microscope_imageprocessing.zstack import edf, projections

SEED = 20261126
LIBRARY_VERSION = microscope_imageprocessing.__version__
RECORD_VERSIONS = ["numpy", "scipy", "skimage", "cv2", "tifffile", "yaml"]
H, W = 48, 64
METRIC_NAMES = [
    "tenengrad",
    "laplacian_variance",
    "brenner_gradient",
    "normalized_variance",
    "vollath_f5",
    "sobel",
    "p98_p2",
    "robust_sharpness_metric",
    "hybrid_sharpness_metric",
    "none",
]

# --------------------------------------------------------------------------- inputs


def _rng(offset=0):
    return np.random.default_rng(SEED + offset)


def _texture(shape, offset=0, sigma=1.0):
    """Smooth random texture scaled to [0, 1]."""
    t = ndimage.gaussian_filter(_rng(offset).random(shape), sigma)
    return (t - t.min()) / (t.max() - t.min())


def _vignette(shape=(H, W), strength=0.4):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    r2 = ((yy - shape[0] / 2) / shape[0]) ** 2 + ((xx - shape[1] / 2) / shape[1]) ** 2
    return 1.0 - strength * r2 / r2.max()


def bayer_u16():
    """A 12-bit mosaic: fine texture plus read noise."""
    scene = _texture((H, W), 1, 0.8) * 3800 + 100 + _rng(2).normal(0, 15, (H, W))
    return np.clip(scene, 0, 4095).astype(np.uint16)


def gray_u16():
    scene = _texture((H, W), 3, 1.2) * 3000 * _vignette() + 400 + _rng(4).normal(0, 10, (H, W))
    return np.clip(scene, 0, 65535).astype(np.uint16)


def rgb_u8():
    planes_ = [_texture((H, W), 10 + c, 1.5) * 180 + 30 for c in range(3)]
    rgb = np.stack(planes_, axis=-1) + _rng(13).normal(0, 4, (H, W, 3))
    return np.clip(rgb, 0, 255).astype(np.uint8)


def background_u16():
    return np.clip(2800 * _vignette() + 400, 0, 65535).astype(np.uint16)


def background_rgb_chw_u8():
    """A (C, H, W) background, the layout apply_flat_field_correction has to transpose."""
    return np.clip(
        np.stack([200 * _vignette(strength=0.3 + 0.1 * c) + 20 for c in range(3)]), 0, 255
    ).astype(np.uint8)


def zstack_u16(n_planes=5, channels=0):
    """Planes that are each sharp in one vertical band and blurred elsewhere."""
    sharp = _texture((H, W), 20, 0.7) * 3000 + 500
    blurred = ndimage.gaussian_filter(sharp, 3.0)
    band = np.minimum(np.arange(W) * n_planes // W, n_planes - 1)[None, :].repeat(H, axis=0)
    stack = []
    for k in range(n_planes):
        plane = np.where(band == k, sharp, blurred) + _rng(30 + k).normal(0, 5, (H, W))
        if channels:
            plane = np.stack([plane * (0.6 + 0.2 * c) for c in range(channels)], axis=-1)
        stack.append(np.clip(plane, 0, 65535).astype(np.uint16))
    return stack


def z_scan():
    """A focus traverse: the same texture blurred by |z|, as nine frames."""
    zs = np.linspace(-4.0, 4.0, 9)
    sharp = _texture((64, 64), 40, 0.7) * 2000 + 300
    frames = [
        np.clip(
            ndimage.gaussian_filter(sharp, 0.3 + abs(z)) + _rng(41).normal(0, 3, sharp.shape),
            0,
            65535,
        ).astype(np.uint16)
        for z in zs
    ]
    return zs, frames


def spots_u8():
    """A dark field with twelve bright spots, for the sparse-signal validity check."""
    img = _rng(50).normal(20, 3, (H, W))
    rows = _rng(51).integers(6, H - 6, 12)
    cols = _rng(52).integers(6, W - 6, 12)
    for r, c in zip(rows, cols):
        img[r - 1 : r + 2, c - 1 : c + 2] += 150
    return np.clip(img, 0, 255).astype(np.uint8)


def flatfield_images(n=45, size=32):
    """Images from one detector: offset + brightness_i * shading * tissue_i."""
    shading = _vignette((size, size), strength=0.35)
    images = []
    for i in range(n):
        tissue = _texture((size, size), 60 + i, 2.0) * 0.8 + 0.6
        brightness = 800 + 1400 * _rng(200 + i).random()
        image = 100 + brightness * shading * tissue + _rng(300 + i).normal(0, 4, (size, size))
        images.append(np.clip(image, 0, 65535).astype(np.uint16))
    return images


def flatfield_profile():
    return flatfield.FlatfieldProfile(
        flatfield=_vignette((H, W), 0.35).astype(np.float32), offset=100.0
    )


# --------------------------------------------------------------------------- debayering


def case_debayer_rggb_u16():
    return CPUDebayer("RGGB").debayer(bayer_u16())


def case_debayer_grbg_u16():
    return CPUDebayer("GRBG").debayer(bayer_u16())


def case_debayer_gbrg_u16():
    return CPUDebayer("GBRG").debayer(bayer_u16())


def case_debayer_bggr_u16():
    return CPUDebayer("BGGR").debayer(bayer_u16())


def case_debayer_rggb_u8():
    return CPUDebayer("RGGB").debayer((bayer_u16() >> 4).astype(np.uint8))


# --------------------------------------------------------------------------- background correction


def case_flatfield_divide_u16():
    return BackgroundCorrectionUtils.apply_flat_field_correction(
        gray_u16(), background_u16(), 1.05, "divide"
    )


def case_flatfield_subtract_u16():
    return BackgroundCorrectionUtils.apply_flat_field_correction(
        gray_u16(), background_u16(), 0.9, "subtract"
    )


def case_flatfield_divide_rgb_u8_chw_background():
    return BackgroundCorrectionUtils.apply_flat_field_correction(
        rgb_u8(), background_rgb_chw_u8(), 1.0, "divide"
    )


def case_background_color_from_mode():
    color, fraction = BackgroundCorrectionUtils.calculate_background_color_from_mode(rgb_u8())
    return np.concatenate([np.asarray(color, dtype=np.float64), [float(fraction)]])


def case_flatfield_fit_profile():
    return flatfield.fit_profile(flatfield_images(), working_size=16).flatfield


def case_flatfield_estimate_offset():
    return np.asarray(flatfield.estimate_offset(flatfield_images()), dtype=np.float64)


def case_flatfield_profile_apply():
    return flatfield_profile().apply(gray_u16())[0]


def case_flatfield_profile_apply_clipped_count():
    bright = np.clip(gray_u16().astype(np.int64) * 20, 0, 65535).astype(np.uint16)
    return np.asarray(flatfield_profile().apply(bright)[1], dtype=np.int64)


# --------------------------------------------------------------------------- Z projections and EDF


def case_projection_max():
    return projections.get_projection("max")(zstack_u16())


def case_projection_min():
    return projections.get_projection("min")(zstack_u16())


def case_projection_sum():
    return projections.get_projection("sum")(zstack_u16())


def case_projection_mean():
    return projections.get_projection("mean")(zstack_u16())


def case_projection_std():
    return projections.get_projection("std")(zstack_u16())


def case_edf_fused_tenengrad():
    return edf.extended_depth_of_field(zstack_u16())


def case_edf_height_map_tenengrad():
    return edf.extended_depth_of_field(zstack_u16(), return_height_map=True)[1]


def case_edf_fused_rgb_modified_laplacian():
    return edf.extended_depth_of_field(zstack_u16(channels=3), metric="modified_laplacian")


def case_edf_fused_variance_no_smoothing():
    return edf.extended_depth_of_field(zstack_u16(), metric="variance", index_smooth=0)


def case_z_offsets():
    return np.asarray(
        projections.generate_z_offsets(10.0, 2.5) + projections.generate_z_offsets(3.0, 1.0),
        dtype=np.float64,
    )


# --------------------------------------------------------------------------- focus


def case_focus_metrics_rgb():
    image = rgb_u8()
    return np.asarray(
        [metrics.resolve_metric(name)(image) for name in METRIC_NAMES], dtype=np.float64
    )


def case_focus_metrics_gray_green_reduction():
    image = rgb_u8()
    return np.asarray(
        [metrics.resolve_metric(name, reduction="green")(image) for name in METRIC_NAMES],
        dtype=np.float64,
    )


def case_to_gray_equal_mean_rgb():
    return metrics.to_gray(rgb_u8())


def case_to_gray_green():
    return metrics.to_gray(rgb_u8(), reduction="green")


def case_to_gray_bgra():
    bgra = np.concatenate([rgb_u8()[..., ::-1], np.full((H, W, 1), 255, np.uint8)], axis=-1)
    return metrics.to_gray(bgra)


def case_sharpness_map_tenengrad():
    return sharpness_maps.tenengrad_map(gray_u16())


def case_sharpness_map_modified_laplacian():
    return sharpness_maps.modified_laplacian_map(gray_u16())


def case_sharpness_map_variance():
    return sharpness_maps.variance_map(gray_u16(), window=5)


def case_validity_texture_and_area():
    ok, stats = validity.texture_and_area(rgb_u8())
    return np.asarray(
        [float(ok), stats["texture"], stats["area"], stats["avg_brightness"]], dtype=np.float64
    )


def case_validity_bright_spot_count():
    ok, stats = validity.bright_spot_count(spots_u8())
    return np.asarray(
        [float(ok), stats["spot_count"], stats["bg_median"], stats["bg_sigma"], stats["p99"]],
        dtype=np.float64,
    )


def case_validity_total_gradient_energy():
    ok, stats = validity.total_gradient_energy(gray_u16())
    return np.asarray([float(ok), stats["gradient_energy"]], dtype=np.float64)


def case_validity_chroma_deviation():
    ok, stats = validity.chroma_deviation(rgb_u8())
    return np.asarray(
        [float(ok), stats["chroma_fraction"], stats["median_chroma"], stats["usable_fraction"]],
        dtype=np.float64,
    )


def case_block_focus_profiles():
    _, frames = z_scan()
    return np.stack([planes.block_focus_profile(frame) for frame in frames])


def case_detect_focus_plane():
    zs, frames = z_scan()
    result = planes.detect_focus_plane(zs, [planes.block_focus_profile(frame) for frame in frames])
    z = np.nan if result.z is None else result.z
    return np.asarray([z, result.n_blocks, result.dispersion, result.n_live], dtype=np.float64)


# --------------------------------------------------------------------------- OME-TIFF I/O round trips


def _write_single(data):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "plane.ome.tif"
        ome_tiff_writer(str(path), 0.325, data)
        return tifffile.imread(path)


def case_ome_tiff_roundtrip_gray_u16():
    return _write_single(gray_u16())


def case_ome_tiff_roundtrip_rgb_u8():
    return _write_single(rgb_u8())


def case_ome_tiff_resolution():
    """Pixels per centimeter in X and Y, and the ResolutionUnit, of the single-plane writer.

    Compared as a ratio, not as the stored rational: tifffile 2026.1.28 writes 1/0.325 um as
    4294967295/139586 and tifffile 2026.3.3 as 400000/13, which differ by 3.1e-6 relative.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "plane.ome.tif"
        ome_tiff_writer(str(path), 0.325, gray_u16())
        with tifffile.TiffFile(path) as tif:
            tags = tif.pages[0].tags
            x_num, x_den = tags["XResolution"].value
            y_num, y_den = tags["YResolution"].value
            unit = int(tags["ResolutionUnit"].value)
    return np.asarray([x_num / x_den, y_num / y_den, unit], dtype=np.float64)


def case_stack_writer_roundtrip_tzc():
    """Frames written out of order, read back by tifffile as the stack its OME-XML declares."""
    size_t, size_z, size_c = 2, 3, 2
    base = _texture((16, 20), 70, 1.0) * 500
    order = [(t, z, c) for t in range(size_t) for z in range(size_z) for c in range(size_c)]
    _rng(71).shuffle(order)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "stack.ome.tif"
        with StackWriter(
            path,
            size_t=size_t,
            size_z=size_z,
            size_c=size_c,
            size_y=16,
            size_x=20,
            dtype=np.uint16,
            pixel_size_um=0.5,
            z_step_um=1.0,
            channel_names=["dapi", "fitc"],
            granularity="single",
            bigtiff=False,
        ) as writer:
            for t, z, c in order:
                frame = (base + 10000 * t + 1000 * z + 100 * c).astype(np.uint16)
                writer.write_frame(frame, t=t, z=z, c=c)
        return tifffile.imread(path)


# --------------------------------------------------------------------------- rules

_SUM_ORDER = "reductions over many elements: summation order follows the SIMD width and the numpy version in the last bits"
_FILTER = "scipy filters sum windows of float64 values; summation order and FMA use differ between builds in the last bits"

RULES = {
    "debayer_rggb_u16": {"kind": "exact"},
    "debayer_grbg_u16": {"kind": "exact"},
    "debayer_gbrg_u16": {"kind": "exact"},
    "debayer_bggr_u16": {"kind": "exact"},
    "debayer_rggb_u8": {"kind": "exact"},
    "flatfield_divide_u16": {"kind": "exact"},
    "flatfield_subtract_u16": {"kind": "exact"},
    "flatfield_divide_rgb_u8_chw_background": {"kind": "exact"},
    "background_color_from_mode": {"kind": "exact"},
    "flatfield_fit_profile": {
        "kind": "tolerance",
        "atol": 1e-6,
        "rtol": 1e-5,
        "reason": "iterative DCT/SVD fit in float32 (scipy.fft, LAPACK); float32 epsilon is 1.2e-7 per operation over hundreds of iterations",
    },
    "flatfield_estimate_offset": {"kind": "exact"},
    "flatfield_profile_apply": {"kind": "exact"},
    "flatfield_profile_apply_clipped_count": {"kind": "exact"},
    "projection_max": {"kind": "exact"},
    "projection_min": {"kind": "exact"},
    "projection_sum": {"kind": "exact"},
    "projection_mean": {"kind": "exact"},
    "projection_std": {"kind": "exact"},
    "edf_fused_tenengrad": {"kind": "exact"},
    "edf_height_map_tenengrad": {"kind": "exact"},
    "edf_fused_rgb_modified_laplacian": {"kind": "exact"},
    "edf_fused_variance_no_smoothing": {"kind": "exact"},
    "z_offsets": {"kind": "exact"},
    "focus_metrics_rgb": {"kind": "tolerance", "atol": 1e-9, "rtol": 1e-12, "reason": _SUM_ORDER},
    "focus_metrics_gray_green_reduction": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _SUM_ORDER,
    },
    "to_gray_equal_mean_rgb": {"kind": "exact"},
    "to_gray_green": {"kind": "exact"},
    "to_gray_bgra": {"kind": "exact"},
    "sharpness_map_tenengrad": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _FILTER,
    },
    "sharpness_map_modified_laplacian": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _FILTER,
    },
    "sharpness_map_variance": {"kind": "tolerance", "atol": 1e-9, "rtol": 1e-12, "reason": _FILTER},
    "validity_texture_and_area": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _SUM_ORDER,
    },
    "validity_bright_spot_count": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _SUM_ORDER,
    },
    "validity_total_gradient_energy": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _SUM_ORDER,
    },
    "validity_chroma_deviation": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _SUM_ORDER,
    },
    "block_focus_profiles": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _SUM_ORDER,
    },
    "detect_focus_plane": {"kind": "tolerance", "atol": 1e-9, "rtol": 1e-12, "reason": _SUM_ORDER},
    "ome_tiff_roundtrip_gray_u16": {"kind": "exact"},
    "ome_tiff_roundtrip_rgb_u8": {"kind": "exact"},
    "ome_tiff_resolution": {
        "kind": "tolerance",
        "atol": 0.0,
        "rtol": 1e-5,
        "reason": "tifffile approximates 1/pixel_size by a rational whose choice changed between versions: 2026.1.28 "
        "wrote 4294967295/139586 and 2026.3.3 wrote 400000/13 for 0.325 um, 3.1e-6 apart (CI run of 2026-11-26)",
    },
    "stack_writer_roundtrip_tzc": {"kind": "exact"},
}

LABELS = {
    "background_color_from_mode": ["r", "g", "b", "fraction"],
    "focus_metrics_rgb": METRIC_NAMES,
    "focus_metrics_gray_green_reduction": METRIC_NAMES,
    "validity_texture_and_area": ["valid", "texture", "area", "avg_brightness"],
    "validity_bright_spot_count": ["valid", "spot_count", "bg_median", "bg_sigma", "p99"],
    "validity_total_gradient_energy": ["valid", "gradient_energy"],
    "validity_chroma_deviation": ["valid", "chroma_fraction", "median_chroma", "usable_fraction"],
    "detect_focus_plane": ["z", "n_blocks", "dispersion", "n_live"],
    "ome_tiff_resolution": ["x_px_per_cm", "y_px_per_cm", "unit"],
}


def all_case_names():
    return sorted(name[len("case_") :] for name in globals() if name.startswith("case_"))
