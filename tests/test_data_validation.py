from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ISO = ROOT / 'syntheticphotometrygrids' / 'feh_m050_afe_p0_vvcrit0.4_full.iso.UBVRIplus'
BC = ROOT / 'bcgrids' / 'UBVRI_GaiaDR3_2MASS'
pytestmark = pytest.mark.data


def read_iso_photometry(path):
    with open(path) as f:
        names = next(l for l in f if l.startswith('# EEP')).split()[1:]
    df = pd.read_csv(path, sep=r'\s+', comment='#', header=None, names=names)
    return df


ISO_ALPHA = ROOT / 'syntheticphotometrygrids' / 'feh_m100_afe_p4_vvcrit0.4_full.iso.UBVRIplus'


@pytest.mark.parametrize('iso_path, afe', [(ISO, 0.0), (ISO_ALPHA, 0.4)], ids=['solar-alpha', 'alpha-enhanced'])
def test_bc_pipeline_matches_mist_isochrone_photometry(iso_path, afe):
    if not (iso_path.exists() and BC.exists()):
        pytest.skip('local MIST grids missing')
    from isofit.bolometric import build_bc_interpolator, add_absolute_mags
    iso = read_iso_photometry(iso_path)
    iso = iso[(iso['log_g'] > 3.5) & (iso['log_Teff'] < np.log10(7000)) & (iso['EEP'] >= 202)]
    grid = pd.DataFrame({'Teff': 10**iso['log_Teff'], 'logg': iso['log_g'],
                         'feh': iso['[Fe/H]'], 'afe': afe, 'logL': iso['log_L']})
    out = add_absolute_mags(grid, build_bc_interpolator(BC))
    for band, key in [('2MASS_Ks', '2MASS_Ks_mag'), ('Gaia_G_EDR3', 'G_mag')]:
        diff = (out[key] - iso[band]).dropna()
        assert len(diff) > 0.9 * len(iso)
        assert np.median(np.abs(diff)) < 0.02, band


GRID = ROOT / 'cache' / 'v2' / 'mist_apogee_interpolator.pkl'
needs_grid = pytest.mark.skipif(not GRID.exists(), reason='run scripts/build_grid.py first')
ROMAN_GRID = ROOT / 'cache' / 'v2' / 'mist_roman_interpolator.pkl'


@pytest.mark.skipif(not ROMAN_GRID.exists(), reason='run scripts/build_grid.py --photometry roman first')
def test_sun_on_roman_grid():
    from isofit.isofit import KiauhokuModels
    from isofit.constants import ROMAN_BANDS
    models = KiauhokuModels.from_file(ROMAN_GRID)
    assert models.magkeys == list(ROMAN_BANDS.values()) and models._ext is not None
    eeps = np.arange(202., 454.)
    theta = np.column_stack([np.ones_like(eeps), np.zeros_like(eeps), np.zeros_like(eeps),
                             eeps, np.full_like(eeps, 100.), np.zeros_like(eeps)])     # 10 pc: absolute mags
    out = models.evaluate(theta, ['age', 'Teff', 'Roman_F062_mag', 'Roman_F213_mag'])
    i = np.nanargmin(np.abs(out[:, 0] - np.log10(4.57e9)))
    assert abs(out[i, 1] - 5772.) < 150.
    # solar absolute AB magnitudes: r ~ 4.65 (Willmer 2018), Ks ~ 5.1
    assert abs(out[i, 2] - 4.65) < 0.15 and abs(out[i, 3] - 5.1) < 0.15


@needs_grid
def test_sun_on_real_grid():
    from isofit.isofit import KiauhokuModels
    models = KiauhokuModels.from_file(GRID)
    # 1 Msun, solar composition: find the EEP where age ~ 4.57 Gyr
    eeps = np.arange(202., 454.)
    theta = np.column_stack([np.ones_like(eeps), np.zeros_like(eeps), np.zeros_like(eeps),
                             eeps, np.full_like(eeps, 1e5), np.zeros_like(eeps)])
    out = models.evaluate(theta, ['age', 'Teff', 'logg', 'radius'])
    i = np.nanargmin(np.abs(out[:, 0] - np.log10(4.57e9)))
    assert abs(out[i, 1] - 5772.) < 150.
    assert abs(out[i, 2] - 4.44) < 0.05
    assert abs(out[i, 3] - 1.0) < 0.1


@needs_grid
@pytest.mark.slow
def test_injection_recovery_real_grid():
    from isofit.isofit import KiauhokuModels, SingleStar
    models = KiauhokuModels.from_file(GRID)
    rng = np.random.default_rng(1)
    truth = np.array([0.95, -0.2, 0.1, 330., 4.0, 0.03])
    keys = ['Teff', 'logg', 'feh', 'afe', '2MASS_J_mag', '2MASS_H_mag', '2MASS_Ks_mag', 'G_mag', 'BP_mag', 'RP_mag']
    errs = dict(Teff=75., logg=0.05, feh=0.05, afe=0.03)
    vals = models.evaluate(truth[None], keys)[0]
    obs = {k: (v + rng.normal(0, errs.get(k, 0.02)), errs.get(k, 0.02)) for k, v in zip(keys, vals)}
    obs['plax'] = (truth[4] + rng.normal(0, 0.02), 0.02)
    star = SingleStar(obs, models, ebv_max=0.1)
    post = star.run_mcmc_fit(seed=3)
    for i, name in enumerate(post.columns[:4]):
        lo, hi = np.percentile(post[name], [0.5, 99.5])
        assert lo < truth[i] < hi, name


@pytest.mark.skipif(not BC.exists(), reason='local MIST BC tables missing')
def test_extinction_table_matches_bc_tables_and_is_monotonic():
    from isofit.bolometric import build_extinction_interpolator, read_bc_table
    from isofit.constants import BC_BANDS
    ext = build_extinction_interpolator(BC)
    d = read_bc_table(BC / 'feh-1.00_afe+0.4.UBVRIplus', all_av=True)
    lt = sorted(d['lgTef'].unique(), key=lambda x: abs(x - np.log10(5000.)))[0]
    s = d[(d['lgTef'] == lt) & (d['logg'] == 4.5)].set_index('Av')
    bands = list(BC_BANDS)
    for av in (0.3, 1.0, 2.0):
        truth = (s.loc[0.0, bands] - s.loc[av, bands]).to_numpy(float)
        got = np.atleast_2d(ext([np.array([lt]), np.array([4.5]), np.array([-1.0]), np.array([0.4]),
                                 np.array([av])], bands))[0]
        assert np.allclose(got, truth, atol=1e-6)
    # extinction grows monotonically with A_V in every band, including between table nodes
    avs = np.linspace(0., 5.9, 60)
    a = np.atleast_2d(ext([np.full(60, lt), np.full(60, 4.5), np.full(60, -1.0), np.full(60, 0.4), avs], bands))
    assert np.all(np.diff(a, axis=0) > 0)
