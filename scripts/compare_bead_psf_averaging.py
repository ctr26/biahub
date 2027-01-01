"""Compare the old and new bead-averaging in ``biahub estimate-psf`` on simulated beads.

    uv run python scripts/compare_bead_psf_averaging.py            # ~30 s on CPU

Beads are simulated with a scalar angular-spectrum detection PSF (NA 1.0, water,
520 nm, 100 nm lateral / 250 nm axial voxels) times a Gaussian light sheet
(sigma 0.8 um), each at a random sub-voxel position, with Poisson shot noise, a
camera offset and gain, and Gaussian read noise. These parameters are assumptions
chosen to resemble a light-sheet bead acquisition, not measured biahub values.

Metrics, each against the true PSF (both normalised to unit sum):
- pedestal: mean of the patch border shell, as a fraction of the PSF peak.
- flux outside support: fraction of the estimate's flux where the true PSF is
  below 0.1% of its peak. The truth row gives the correct value (the PSF's own
  faint wings); far above it means a pedestal or noise floor, below it means
  faint wings were cut.
- PSF L1 error: sum |estimate - truth| after sub-voxel alignment. 0 is perfect,
  2 is disjoint.
- mid-band |OTF| ratio: |OTF| averaged over the shell at half the lateral cut-off
  (kz = 0), divided by the true value. 1 is right; Tikhonov's effective
  regularisation at that frequency scales as 1 / ratio^2.
- OTF error: relative L2 error of |OTF| within the lateral cut-off.
"""

from __future__ import annotations

import argparse

import numpy as np

from biahub.estimate_psf import _fourier_shift, _subpixel_shift, average_bead_psfs

PATCH = (41, 61, 61)  # z, y, x voxels
DX, DZ, WAVELENGTH, N_MEDIUM, NA = 0.1, 0.25, 0.52, 1.33, 1.0  # um, um, um, -, -
SHEET_SIGMA_Z = 0.8  # um


def light_sheet_psf(shape=PATCH, shift=(0.0, 0.0, 0.0)):
    n_lat = 64
    k = np.fft.fftfreq(n_lat, DX)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    kr = np.hypot(kx, ky)
    kz = np.sqrt(np.clip((N_MEDIUM / WAVELENGTH) ** 2 - kr**2, 0, None))
    pupil = (kr <= NA / WAVELENGTH) * np.exp(
        -2j * np.pi * (kx * shift[1] + ky * shift[2]) * DX
    )
    zs = (np.arange(shape[0]) - shape[0] // 2 - shift[0]) * DZ
    psf = np.array(
        [np.abs(np.fft.ifft2(pupil * np.exp(2j * np.pi * kz * z))) ** 2 for z in zs]
    )
    psf = np.fft.fftshift(psf, axes=(1, 2))
    c = n_lat // 2
    psf = psf[
        :,
        c - shape[1] // 2 : c - shape[1] // 2 + shape[1],
        c - shape[2] // 2 : c - shape[2] // 2 + shape[2],
    ]
    psf *= np.exp(-(zs**2) / (2 * SHEET_SIGMA_Z**2))[:, None, None]
    return psf / psf.sum()


def simulate_beads(rng, n_beads, flux_range, offset=100.0, gain=2.0, background=5.0, read=1.5):
    beads = []
    for _ in range(n_beads):
        photons = rng.uniform(*flux_range) * light_sheet_psf(shift=rng.uniform(-0.5, 0.5, 3))
        electrons = rng.poisson(photons + background)
        beads.append(offset + gain * electrons + rng.normal(0, gain * read, PATCH))
    return np.stack(beads)


def legacy_average(bzyx_data):
    """``biahub estimate-psf`` before this change (estimate_psf.py, lines 100-107)."""
    normalized = bzyx_data / np.max(bzyx_data, axis=(-3, -2, -1))[:, None, None, None]
    average_psf = np.mean(normalized, axis=0)
    average_psf -= np.min(average_psf)
    average_psf /= np.max(average_psf)
    return average_psf


def border(a, width=2):
    mask = np.ones(a.shape, bool)
    mask[tuple(slice(width, -width) for _ in a.shape)] = False
    return a[mask]


def mid_band_otf(psf):
    otf = np.abs(np.fft.fftn(psf)) / psf.sum()
    kz, ky, kx = np.meshgrid(
        *[np.fft.fftfreq(n, d) for n, d in zip(psf.shape, (DZ, DX, DX), strict=True)],
        indexing="ij",
    )
    kr = np.hypot(kx, ky)
    cutoff = 2 * NA / WAVELENGTH
    shell = (kz == 0) & (np.abs(kr - cutoff / 2) < 0.6 / (PATCH[1] * DX))
    return otf[shell].mean(), otf, kr <= cutoff


def metrics(estimate, truth):
    estimate = estimate / estimate.sum()
    estimate_ft = np.fft.fftn(estimate)
    aligned = _fourier_shift(estimate_ft, _subpixel_shift(estimate_ft, np.fft.fftn(truth)))
    mid, otf, support = mid_band_otf(estimate)
    mid_true, otf_true, _ = mid_band_otf(truth)
    return {
        "pedestal/peak": border(estimate).mean() / estimate.max(),
        "flux outside": estimate[truth < 1e-3 * truth.max()].sum(),
        "L1 error": np.abs(aligned - truth).sum(),
        "mid |OTF| ratio": mid / mid_true,
        "OTF error": np.linalg.norm((otf - otf_true)[support])
        / np.linalg.norm(otf_true[support]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-beads", type=int, default=100)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    truth = light_sheet_psf()
    header = f"{'beads':>6s} {'method':>6s} " + " ".join(
        f"{k:>17s}"
        for k in ("pedestal/peak", "flux outside", "L1 error", "mid |OTF| ratio", "OTF error")
    )
    print(header)
    print(
        f"{'':>6s} {'truth':>6s} "
        + " ".join(f"{v:17.4f}" for v in metrics(truth, truth).values())
    )
    for label, flux in [("dim", (2e3, 5e4)), ("bright", (2e4, 5e5))]:
        beads = simulate_beads(rng, args.n_beads, flux)
        for method, psf in [("old", legacy_average(beads)), ("new", average_bead_psfs(beads))]:
            m = metrics(psf, truth)
            print(f"{label:>6s} {method:>6s} " + " ".join(f"{v:17.4f}" for v in m.values()))


if __name__ == "__main__":
    main()
