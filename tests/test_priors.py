import numpy as np
from isofit.isofit import ln_distance_prior, ln_kroupa_prior


def test_distance_prior_peaks_at_2L():
    # d^2 exp(-d/L) peaks at d = 2L
    d = np.linspace(100., 10000., 20000)
    lp = ln_distance_prior(d, lscale=1350.)
    assert abs(d[np.argmax(lp)] - 2700.) < 5.


def test_distance_prior_decreases_at_large_d():
    assert ln_distance_prior(20000.) < ln_distance_prior(3000.)


def test_kroupa_continuous_at_half_solar_mass():
    assert np.isclose(ln_kroupa_prior(0.5 - 1e-9), ln_kroupa_prior(0.5 + 1e-9), atol=1e-6)


def test_kroupa_slopes():
    assert np.isclose(ln_kroupa_prior(0.2) - ln_kroupa_prior(0.1), -1.3 * np.log(2.))
    assert np.isclose(ln_kroupa_prior(2.0) - ln_kroupa_prior(1.0), -2.3 * np.log(2.))
