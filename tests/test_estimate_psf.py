import numpy as np
import pytest

from biahub.estimate_psf import _subpixel_shift, average_bead_psfs


def shift_between(moving, reference):
    return _subpixel_shift(np.fft.fftn(moving), np.fft.fftn(reference))


PATCH = (21, 41, 41)
SIGMA = np.array([2.0, 1.5, 1.5])  # voxels


def gaussian_psf(shift=(0.0, 0.0, 0.0)):
    grids = np.meshgrid(*[np.arange(n) - n // 2 for n in PATCH], indexing="ij")
    r2 = sum(((g - s) / sig) ** 2 for g, s, sig in zip(grids, shift, SIGMA, strict=True))
    psf = np.exp(-0.5 * r2)
    return psf / psf.sum()


def simulate_beads(rng, n_beads=60, flux=(2e3, 5e4), offset=100.0, background=5.0, read=1.5):
    beads = []
    for _ in range(n_beads):
        photons = rng.uniform(*flux) * gaussian_psf(rng.uniform(-0.5, 0.5, 3))
        beads.append(offset + rng.poisson(photons + background) + rng.normal(0, read, PATCH))
    return np.stack(beads)


def legacy_average(bzyx_data):
    """Bead averaging in ``biahub estimate-psf`` before the fix."""
    normalized = bzyx_data / np.max(bzyx_data, axis=(-3, -2, -1))[:, None, None, None]
    average_psf = np.mean(normalized, axis=0)
    average_psf -= np.min(average_psf)
    return average_psf / np.max(average_psf)


def flux_outside_support(psf, truth):
    """Fraction of ``psf`` flux where the true PSF is below 0.1% of its peak."""
    return psf[truth < 1e-3 * truth.max()].sum() / psf.sum()


@pytest.fixture(scope="module")
def beads():
    return simulate_beads(np.random.default_rng(0))


def test_unit_sum_and_non_negative(beads):
    psf = average_bead_psfs(beads)
    assert psf.shape == PATCH
    assert psf.min() >= 0
    assert psf.sum() == pytest.approx(1.0)


def test_no_pedestal(beads):
    truth = gaussian_psf()
    new = average_bead_psfs(beads)
    old = legacy_average(beads)
    # The old order leaves a positive pedestal holding a large share of the integral.
    assert flux_outside_support(old, truth) > 0.2
    assert flux_outside_support(new, truth) < 0.01


@pytest.mark.parametrize("patch", [(61, 61, 61)])
def test_no_noise_floor_in_large_patch(patch):
    # Large patches (the default is 101^3) hold many noise voxels; none may survive.
    rng = np.random.default_rng(2)
    grids = np.meshgrid(*[np.arange(n) - n // 2 for n in patch], indexing="ij")
    beads = []
    for _ in range(20):
        s = rng.uniform(-0.5, 0.5, 3)
        g = np.exp(
            -0.5 * sum(((x - o) / sig) ** 2 for x, o, sig in zip(grids, s, SIGMA, strict=True))
        )
        beads.append(
            100
            + rng.poisson(rng.uniform(2e3, 5e4) * g / g.sum() + 5.0)
            + rng.normal(0, 1.5, patch)
        )
    g = np.exp(-0.5 * sum((x / sig) ** 2 for x, sig in zip(grids, SIGMA, strict=True)))
    truth = g / g.sum()
    psf = average_bead_psfs(np.stack(beads))
    assert flux_outside_support(psf, truth) < 0.01
    assert np.abs(psf - truth).sum() < 0.15


def test_recovers_true_psf_better_than_legacy(beads):
    truth = gaussian_psf()
    new = average_bead_psfs(beads)
    old = legacy_average(beads)
    old = old / old.sum()
    new_err = np.abs(new - truth).sum()
    old_err = np.abs(old - truth).sum()
    assert new_err < 0.15
    assert new_err < old_err / 3
    otf_err = lambda p: np.linalg.norm(np.abs(np.fft.fftn(p)) - np.abs(np.fft.fftn(truth)))  # noqa: E731
    assert otf_err(new) < otf_err(old) / 3


def test_registration_centres_psf(beads):
    psf = average_bead_psfs(beads)
    shift = shift_between(psf, gaussian_psf())
    assert np.all(np.abs(shift) < 0.2)


def test_registration_reduces_blur():
    rng = np.random.default_rng(1)
    # Large sub-voxel and integer offsets: without registration the average is wider.
    beads = np.stack([1e5 * gaussian_psf(rng.uniform(-2, 2, 3)) + 10.0 for _ in range(30)])
    truth = gaussian_psf()
    err_reg = np.abs(average_bead_psfs(beads, register=True) - truth).sum()
    err_unreg = np.abs(average_bead_psfs(beads, register=False) - truth).sum()
    assert err_reg < 0.05
    assert err_reg < err_unreg / 3


def test_invariant_to_offset_and_gain(beads):
    a = average_bead_psfs(beads)
    b = average_bead_psfs(3.0 * beads + 250.0)
    np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-7)


def test_subpixel_shift_recovers_known_shift():
    shift = np.array([0.3, -0.4, 0.25])
    estimate = shift_between(gaussian_psf(shift), gaussian_psf())
    np.testing.assert_allclose(estimate, -shift, atol=0.05)


@pytest.mark.parametrize("position", [(2, 5, 5), (10, 22, 22)])
def test_hot_pixel_does_not_corrupt_psf(beads, position):
    # One saturated voxel in one bead, far from or next to the core.
    corrupted = beads.copy()
    corrupted[0][position] = 65535
    truth = gaussian_psf()
    assert np.abs(average_bead_psfs(corrupted) - truth).sum() < 0.05


def test_nan_input_raises(beads):
    corrupted = beads.copy()
    corrupted[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        average_bead_psfs(corrupted)
