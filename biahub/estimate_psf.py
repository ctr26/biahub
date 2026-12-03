import gc
import time

from pathlib import Path

import click
import numpy as np
import torch

from iohub.ngff import open_ome_zarr
from iohub.ngff.models import TransformationMeta
from scipy import fft, ndimage

from biahub.characterize_psf import detect_peaks, extract_beads
from biahub.cli.parsing import config_filepath, input_position_dirpaths, output_dirpath
from biahub.settings import PsfFromBeadsSettings
from biahub.utils.config import yaml_to_model


def _border_shell(zyx_data: np.ndarray, width: int) -> np.ndarray:
    """Voxels within ``width`` of any face of the patch."""
    mask = np.ones(zyx_data.shape, dtype=bool)
    mask[tuple(slice(width, -width) for _ in zyx_data.shape)] = False
    return zyx_data[mask]


def _subpixel_shift(moving_ft: np.ndarray, reference_ft: np.ndarray) -> np.ndarray:
    """Shift (in voxels) that best aligns ``moving`` to ``reference``.

    Both inputs are Fourier transforms. Integer peak of the cross-correlation,
    refined on each axis by a 3-point parabola through the peak and its neighbours.
    """
    xcorr = np.real(fft.ifftn(reference_ft * np.conj(moving_ft), workers=-1))
    peak = np.unravel_index(np.argmax(xcorr), xcorr.shape)
    shift = []
    for axis, n in enumerate(xcorr.shape):
        index = list(peak)
        values = []
        for step in (-1, 0, 1):
            index[axis] = (peak[axis] + step) % n
            values.append(xcorr[tuple(index)])
        denominator = values[0] - 2 * values[1] + values[2]
        frac = 0.5 * (values[0] - values[2]) / denominator if denominator != 0 else 0.0
        s = peak[axis] + frac
        shift.append(s - n if s > n / 2 else s)
    return np.array(shift)


def _fourier_shift(zyx_ft: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Sub-voxel translation by a Fourier phase ramp (no interpolation blur).

    Takes and returns real space via the transform ``zyx_ft``. The patch is treated
    as periodic, so it should be background-free at its border.
    """
    return np.real(fft.ifftn(ndimage.fourier_shift(zyx_ft, shift), workers=-1))


def _centring_shift(zyx_data: np.ndarray, fraction: float = 0.1) -> np.ndarray:
    """Shift that centres a patch on its centre of mass.

    Uses voxels above ``fraction`` of the peak; the target is index n // 2 per axis.
    """
    weights = np.where(zyx_data > fraction * zyx_data.max(), zyx_data, 0.0)
    centroid = ndimage.center_of_mass(weights)
    return np.array([n // 2 for n in zyx_data.shape]) - np.array(centroid)


def _find_hot_voxels(
    zyx_data: np.ndarray, noise_sigma: float, ratio: float = 4.0, n_sigma: float = 5.0
) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Find isolated hot voxels in a background-subtracted patch.

    A voxel is hot if it exceeds ``ratio`` x the brightest of its 26 neighbours
    (floored at 0) plus ``n_sigma`` x the noise. A Nyquist-sampled PSF peak never
    does, since its neighbours hold a sizeable fraction of its intensity; a hot or
    saturated camera pixel, or a cosmic-ray hit, does. Returns the hot voxels'
    indices and replacement values (the median of their neighbours).
    """
    footprint = np.ones((3,) * zyx_data.ndim, dtype=bool)
    footprint[(1,) * zyx_data.ndim] = False
    neighbour_max = ndimage.maximum_filter(zyx_data, footprint=footprint, mode="nearest")
    hot = zyx_data > ratio * np.clip(neighbour_max, 0, None) + n_sigma * noise_sigma
    index = np.nonzero(hot)
    padded = np.pad(zyx_data, 1, mode="edge")
    values = np.array(
        [
            np.median(padded[tuple(slice(c, c + 3) for c in voxel)][footprint])
            for voxel in zip(*index, strict=True)
        ],
        dtype=np.float32,
    )
    return index, values


def average_bead_psfs(
    bzyx_data: np.ndarray,
    border_width: int = 2,
    register: bool = True,
    threshold_sigma: float = 3.0,
) -> np.ndarray:
    """Average bead patches into a background-free, unit-sum PSF.

    The order of operations follows standard measured-PSF practice: remove
    background, align, accumulate, then normalise. The Huygens PSF Distiller
    accumulates beads into "an average bead with higher SNR" and outputs a PSF
    with "no background signal" that is "centered, normalized"
    (https://svi.nl/Huygens%20PSF%20Distiller); Huygens aligns beads by centre of
    mass "with sub-pixel accuracy" (https://svi.nl/FaqPSF). This function uses
    cross-correlation instead of centre of mass for the per-bead alignment, which
    is less sensitive to noise in dim beads, and does not fit or denoise the PSF.

    1. Remove each bead's own background (median of its border shell) *before*
       anything else. This assumes the border holds no PSF signal, so patches
       should be at least ~2x the PSF extent (the default patch is 101 voxels).
       Isolated hot voxels (hot or saturated camera pixels) are replaced by the
       median of their neighbours, since one can otherwise dominate the sum.
    2. Register beads with sub-voxel precision by cross-correlation against a
       template: the running sum, moved so its centre of mass (above 10% of the
       peak) sits at the patch centre, index n // 2. Refined once.
    3. Sum the registered beads, so bright beads carry proportionally more weight.
       Under pure shot noise with known background this is the maximum-likelihood
       estimate of a common PSF shape; with read noise and an estimated background
       it is approximately so. Per-bead peak normalisation instead gives dim, noisy
       beads the same weight as bright ones.
    4. Remove the residual pedestal (median of the summed border). Keep only the
       PSF support: the connected region containing the peak where the sum exceeds
       ``threshold_sigma`` x the robust border noise, dilated by 2 voxels. Voxels
       outside it are set to zero, so isolated noise in a large patch does not add
       up to a spurious floor.
    5. Clip negatives and normalise to unit sum, so the PSF conserves flux.

    The previous code peak-normalised each raw patch, averaged, and then subtracted
    the global minimum. The minimum sits below the mean background by several
    noise standard deviations, so a positive pedestal remains over the whole patch.
    It is small relative to the peak but, summed over the patch, it can dominate the
    PSF integral and suppress the mid-band OTF.

    Parameters
    ----------
    bzyx_data : np.ndarray
        Bead patches, shape (B, Z, Y, X), all the same shape.
    border_width : int
        Width in voxels of the border shell used to estimate background and noise.
    register : bool
        Register beads with sub-voxel precision before summing.
    threshold_sigma : float
        Threshold, in units of the robust border noise, that defines the PSF support.

    Returns
    -------
    np.ndarray
        Averaged PSF, shape (Z, Y, X), float32, non-negative, summing to 1.
    """
    if not np.all(np.isfinite(bzyx_data)):
        raise ValueError("Bead patches contain NaN or infinite values.")
    backgrounds = []
    hot_voxels = []
    for bead in bzyx_data:
        shell = _border_shell(bead, border_width)
        backgrounds.append(np.median(shell))
        noise_sigma = 1.4826 * np.median(np.abs(shell - backgrounds[-1]))
        hot_voxels.append(_find_hot_voxels(bead - backgrounds[-1], noise_sigma))

    def cleaned_bead(i):
        bead = bzyx_data[i].astype(np.float32) - backgrounds[i]
        index, value = hot_voxels[i]
        bead[index] = value
        return bead

    psf = np.zeros(bzyx_data.shape[1:], dtype=np.float64)
    for i in range(len(bzyx_data)):
        psf += cleaned_bead(i)
    if register:
        for _ in range(2):  # register to the unregistered sum, then refine once
            template_ft = fft.fftn(
                _fourier_shift(fft.fftn(psf, workers=-1), _centring_shift(psf)),
                workers=-1,
            )
            psf = np.zeros_like(psf)
            for i in range(len(bzyx_data)):
                ft = fft.fftn(cleaned_bead(i), workers=-1)
                psf += _fourier_shift(ft, _subpixel_shift(ft, template_ft))

    shell = _border_shell(psf, border_width)
    psf -= np.median(shell)
    noise_sigma = 1.4826 * np.median(np.abs(shell - np.median(shell)))
    labels, _ = ndimage.label(psf > threshold_sigma * noise_sigma)
    peak_label = labels[np.unravel_index(np.argmax(psf), psf.shape)]
    support = ndimage.binary_dilation(labels == peak_label, iterations=2)
    psf[~support] = 0.0
    psf = np.clip(psf, 0, None)
    return (psf / psf.sum()).astype(np.float32)


@click.command("estimate-psf")
@input_position_dirpaths()
@config_filepath()
@output_dirpath()
def estimate_psf_cli(
    input_position_dirpaths: list[str],
    config_filepath: Path,
    output_dirpath: str,
):
    """Estimate the point spread function (PSF) from bead images.

    >>> biahub estimate-psf -i ./beads.zarr/*/*/* -c ./psf_params.yml -o ./psf.zarr
    """
    # Convert string paths to Path objects
    output_dirpath = Path(output_dirpath)

    # Load the first position
    click.echo("Loading data...")
    pzyx_data = []
    for input_position_dirpath in input_position_dirpaths:
        with open_ome_zarr(str(input_position_dirpath), mode="r") as input_dataset:
            T, C, Z, Y, X = input_dataset.data.shape
            pzyx_data.append(input_dataset["0"][0, 0])
            zyx_scale = input_dataset.scale[-3:]

    try:
        pzyx_data = np.array(pzyx_data)
    except Exception:
        raise ValueError("Concatenating position arrays failed.") from None

    # Read settings
    settings = yaml_to_model(config_filepath, PsfFromBeadsSettings)
    patch_size = (
        settings.axis0_patch_size,
        settings.axis1_patch_size,
        settings.axis2_patch_size,
    )

    # Some of these settings can be moved to PsfFromBeadsSettings as needed
    bead_detection_settings = {
        "block_size": (64, 64, 32),
        "blur_kernel_size": 3,
        "nms_distance": 32,
        "min_distance": 50,
        "threshold_abs": 200.0,
        "max_num_peaks": 2000,
        "exclude_border": (5, 10, 5),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }

    pbzyx_data = []
    for zyx_data in pzyx_data:
        # Detect and extract bead patches
        click.echo("Detecting beads...")
        t1 = time.time()
        peaks = detect_peaks(
            zyx_data,
            **bead_detection_settings,
            verbose=True,
        )
        gc.collect()

        torch.cuda.empty_cache()
        t2 = time.time()
        click.echo(f"Time to detect peaks: {t2 - t1}")

        beads, _ = extract_beads(
            zyx_data=zyx_data,
            points=peaks,
            scale=zyx_scale,
            patch_size=tuple([a * b for a, b in zip(patch_size, zyx_scale, strict=True)]),
        )

        # Filter PSFs with non-standard shapes
        filtered_beads = [x for x in beads if x.shape == beads[0].shape]
        bzyx_data = np.stack(filtered_beads)
        pbzyx_data.append(bzyx_data)

    bzyx_data = np.concatenate(pbzyx_data)
    click.echo(f"Total beads: {bzyx_data.shape[0]}")

    average_psf = average_bead_psfs(bzyx_data)

    # Save
    with open_ome_zarr(
        output_dirpath, layout="hcs", mode="w", channel_names=["PSF"]
    ) as output_dataset:
        pos = output_dataset.create_position("0", "0", "0")
        array = pos.create_zeros(
            name="0",
            shape=2 * (1,) + average_psf.shape,
            chunks=2 * (1,) + average_psf.shape,
            dtype=np.float32,
            transform=[TransformationMeta(type="scale", scale=2 * (1,) + tuple(zyx_scale))],
        )
        array[0, 0] = average_psf
