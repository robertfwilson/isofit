import numpy as np
import pytest
from tests.conftest import toy_columns
from isofit.isofit import SingleStar

TRUE = np.array([1.0, 0.0, 0.2, 230.0, 5.0, 0.02])


def toy_obs(theta=TRUE):
    m, f, a, e, plax, ebv = theta
    c = toy_columns(m, f, a, e)
    from isofit.isofit import extinction
    dmod = 5 * np.log10(1000 / plax) - 5
    return {'Teff': (c['Teff'], 50.), 'logg': (c['logg'], 0.05), 'feh': (c['feh'], 0.05),
            'afe': (c['afe'], 0.03), 'plax': (plax, 0.05),
            '2MASS_Ks_mag': (c['2MASS_Ks_mag'] + dmod + extinction('2MASS_Ks_mag', ebv), 0.02)}


def test_lnpost_vec_matches_scalar(toy_models):
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1)
    thetas = np.array([TRUE, TRUE + [0.02, 0.05, 0.0, 3.0, 0.1, 0.01]])
    vec = star.mcmc_lnpost_vec(thetas)
    assert np.allclose(vec, [star.mcmc_lnpost(t) for t in thetas])


def test_lnpost_prefers_truth(toy_models):
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1)
    worse = TRUE + [0.1, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert star.mcmc_lnpost(TRUE) > star.mcmc_lnpost(worse)


@pytest.mark.parametrize('bad', [
    [1.0, 0.0, 0.2, 230.0, -1.0, 0.02],    # negative parallax
    [1.0, 0.0, 0.2, 230.0, 5.0, -0.01],    # negative ebv
    [1.0, 0.0, 0.2, 230.0, 5.0, 0.5],      # ebv above ebv_max
    [5.0, 0.0, 0.2, 230.0, 5.0, 0.02],     # off grid
])
def test_invalid_is_minus_inf(toy_models, bad):
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1)
    assert star.mcmc_lnpost(np.array(bad)) == -np.inf


def test_age_limit(toy_models):
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1, age_lim=9.0)   # toy ages are > 9.0
    assert star.mcmc_lnpost(TRUE) == -np.inf


def test_initial_guess_near_truth(toy_models):
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1)
    x0 = star.initial_guess()
    assert np.isfinite(star.mcmc_lnpost(x0))
    assert abs(x0[0] - TRUE[0]) < 0.05 and abs(x0[3] - TRUE[3]) < 5


@pytest.mark.slow
def test_mcmc_recovers_truth(toy_models):
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1)
    post = star.run_mcmc_fit(nwalkers=24, nsteps=1500, ndiscard=500, seed=42)
    assert list(post.columns) == ['initial_mass', 'initial_feh', 'initial_afe', 'eep', 'plax', 'ebv']
    lo, hi = np.percentile(post['initial_mass'], [0.5, 99.5])
    assert lo < TRUE[0] < hi
    assert 0.1 < star.diagnostics['acceptance'] < 0.8
    errs = star.return_fit_errs()
    assert {'Teff', 'Teff_e', 'Teff_E', 'distance', 'age'} <= set(errs.columns)
    assert len(errs) == 1


def _toy_models_with_nans():
    import pandas as pd
    import kiauhoku as kh
    from isofit.constants import INDEX_NAMES
    from isofit.isofit import KiauhokuModels
    from tests.conftest import toy_columns as tc
    idx = pd.MultiIndex.from_product(
        [[0.8, 0.9, 1.0, 1.1, 1.2], [-0.5, 0.0, 0.5], [0.0, 0.2, 0.4], np.arange(202., 262.)],
        names=INDEX_NAMES)
    lv = [idx.get_level_values(i).to_numpy() for i in range(4)]
    df = pd.DataFrame(tc(*lv), index=idx)
    low = lv[0] == 0.8
    df.loc[low, ['2MASS_Ks_mag', 'G_mag']] = np.nan     # photometry missing at the edge
    df.loc[lv[0] == 1.2, 'dt_deep'] = np.nan            # bad dt_deep, observables fine
    return KiauhokuModels(kh.StarGrid(df, name='toy_nan').to_interpolator())


def test_initial_guess_with_nan_nodes():
    star = SingleStar(toy_obs(), _toy_models_with_nans(), ebv_max=0.1)
    x0 = star.initial_guess()
    assert np.isfinite(star.mcmc_lnpost(x0))
    assert abs(x0[0] - TRUE[0]) < 0.05


def test_initial_guess_without_parallax(toy_models):
    obs = toy_obs()
    del obs['plax']
    c = toy_columns(*TRUE[:4])
    obs['G_mag'] = (c['G_mag'] + 5 * np.log10(1000 / TRUE[4]) - 5, 0.02)
    star = SingleStar(obs, toy_models, ebv_max=0.1)
    x0 = star.initial_guess()
    assert np.isfinite(star.mcmc_lnpost(x0))
    assert abs(x0[4] - TRUE[4]) < 0.2 * TRUE[4]


def test_negative_parallax_treated_as_missing(toy_models):
    obs = toy_obs()
    obs['plax'] = (-1.0, 0.05)
    star = SingleStar(obs, toy_models, ebv_max=0.1)
    x0 = star.initial_guess()
    # the node/distance-modulus start must not use the bad parallax (no division by it, finite result)
    assert x0[4] > 0 and np.isfinite(star.mcmc_lnpost(x0))


def test_initial_guess_raises_when_no_node_allowed(toy_models):
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1, age_lim=9.0)
    with pytest.raises(ValueError):
        star.initial_guess()


def test_initial_guess_skips_best_node_with_nan_neighbour():
    import pandas as pd
    import kiauhoku as kh
    from isofit.constants import INDEX_NAMES
    from isofit.isofit import KiauhokuModels
    idx = pd.MultiIndex.from_product(
        [[0.8, 0.9, 1.0, 1.1, 1.2], [-0.5, 0.0, 0.5], [0.0, 0.2, 0.4], np.arange(202., 262.)],
        names=INDEX_NAMES)
    lv = [idx.get_level_values(i).to_numpy() for i in range(4)]
    df = pd.DataFrame(toy_columns(*lv), index=idx)
    # best node (1.0, 0.0, 0.2, 230) is the only mass=1.0 row kept: its NaN-padded neighbours make every
    # interpolation touching it (including all Nelder-Mead start vertices) non-finite
    df = df[(lv[0] != 1.0) | ((lv[1] == 0.0) & (lv[2] == 0.2) & (lv[3] == 230.))]
    models = KiauhokuModels(kh.StarGrid(df, name='toy_hole').to_interpolator())
    star = SingleStar(toy_obs(), models, ebv_max=0.1)
    assert not np.isfinite(star.mcmc_lnpost(np.array([1.0, 0.0, 0.2, 230.0, 5.0, 0.02])))
    x0 = star.initial_guess()
    assert np.isfinite(star.mcmc_lnpost(x0))
    # one candidate per chunk forces the walk down the chi^2 ranking past the NaN best node
    x1 = star.initial_guess(n_candidates=1)
    assert np.isfinite(star.mcmc_lnpost(x1))


@pytest.mark.parametrize('kw', [dict(nsteps=100, ndiscard=100), dict(nsteps=100, ndiscard=200),
                                dict(nsteps=100, ndiscard=10, moves='bogus')])
def test_run_mcmc_fit_rejects_bad_args(toy_models, kw):
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1)
    with pytest.raises(ValueError):
        star.run_mcmc_fit(nwalkers=16, **kw)


@pytest.mark.parametrize('moves', ['stretch', 'de'])
def test_run_mcmc_fit_moves_and_diagnostics(toy_models, moves):
    from isofit.constants import THETA_NAMES
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1)
    post = star.run_mcmc_fit(nwalkers=16, nsteps=300, ndiscard=100, thin=5, seed=1, moves=moves)
    assert len(post) == 16 * 200 // 5 and np.isfinite(post.to_numpy()).all()
    d = star.diagnostics
    assert {'acceptance', 'tau_max', 'ess', 'nsteps', 'converged'} | {'tau_' + k for k in THETA_NAMES} <= set(d)
    taus = np.array([d['tau_' + k] for k in THETA_NAMES])
    assert np.isclose(d['tau_max'], np.nanmax(taus))
    assert np.isclose(d['ess'], 16 * 200 / d['tau_max'])
    assert d['converged'] == bool(200 > 50 * d['tau_max'])


FLAGS = ['flag_age_lim', 'flag_ebv_edge', 'flag_eep_edge', 'flag_feh_edge', 'flag_mass_edge']


def _set_posterior(star, center, n=400, seed=0):
    import pandas as pd
    from isofit.constants import THETA_NAMES
    rng = np.random.default_rng(seed)
    thetas = np.asarray(center) + rng.normal(0., 1., (n, 6)) * [1e-3, 1e-3, 1e-3, 0.1, 1e-3, 1e-5]
    star.mcmc_posterior = pd.DataFrame(thetas, columns=THETA_NAMES)
    star.posterior_models = star.StarModels.interpolate(thetas)
    star.physical_posterior = None


def test_flags_central_posterior_sets_none(toy_models):
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1)
    _set_posterior(star, TRUE)
    errs = star.return_fit_errs()
    assert not errs.loc[0, FLAGS].any()


def test_flag_age_lim(toy_models):
    age_true = toy_columns(*TRUE[:4])['age']
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1, age_lim=age_true + 0.005)
    _set_posterior(star, TRUE)
    errs = star.return_fit_errs()
    assert errs.loc[0, 'flag_age_lim'] and not errs.loc[0, FLAGS[1:]].any()


def test_flags_grid_edges(toy_models):
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1)
    _set_posterior(star, [0.805, 0.48, 0.2, 203.5, 5.0, 0.001])
    errs = star.return_fit_errs()
    assert errs.loc[0, FLAGS[1:]].all() and not errs.loc[0, 'flag_age_lim']
    star = SingleStar(toy_obs(), toy_models, ebv_max=0.1)
    _set_posterior(star, [1.195, 0.0, 0.2, 230., 5.0, 0.098])     # upper mass edge, ebv near ebv_max
    errs = star.return_fit_errs()
    assert errs.loc[0, 'flag_mass_edge'] and errs.loc[0, 'flag_ebv_edge']


def test_minor_mode_fraction():
    from isofit.isofit import minor_mode_fraction, MULTIMODAL_FRAC
    rng = np.random.default_rng(3)
    assert minor_mode_fraction(rng.normal(9.6, 0.1, 10000)) == 0.
    assert minor_mode_fraction(9. + rng.lognormal(0., 0.5, 10000)) == 0.    # skewed but unimodal
    two = np.concatenate([rng.normal(9.3, 0.05, 7000), rng.normal(9.7, 0.05, 3000)])
    assert abs(minor_mode_fraction(two) - 0.3) < 0.02
    assert minor_mode_fraction(two) > MULTIMODAL_FRAC
    # overlapping components with no dip between them are one mode
    assert minor_mode_fraction(np.concatenate([rng.normal(9.5, 0.1, 5000), rng.normal(9.6, 0.1, 5000)])) == 0.
    assert minor_mode_fraction(np.full(100, 9.5)) == 0. and minor_mode_fraction([np.nan] * 5) == 0.
