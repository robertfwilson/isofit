import numpy as np
import pandas as pd
import pytest
import kiauhoku as kh
from isofit.constants import INDEX_NAMES

RAW = ['star_age', 'star_mass', 'log_L', 'log_Teff', 'log_R', 'log_g', 'surface_h1', 'surface_fe56', 'phase']


def write_fake_eep(path, initial_mass, n=300, fe_drop=0.0):
    """Minimal file in MIST .track.eep layout: 11 header lines, then column numbers, names, data."""
    age = np.logspace(5, 10, n)
    fe = np.full(n, 1.0e-3)
    fe[1:] *= 10**(-fe_drop)                       # surface Fe depleted after row 0
    data = np.column_stack([age, np.full(n, initial_mass), np.linspace(-1, 1, n),
                            np.full(n, 3.76), np.linspace(-0.1, 0.3, n), np.linspace(4.6, 4.0, n),
                            np.full(n, 0.7), fe, np.zeros(n)])
    header = ['# MIST version number  = 2.5', '# MESA revision number =    11701', '# ---',
              '#  Yinit        Zinit   [Fe/H]   [a/Fe]  v/vcrit', '# 0.2630  1.07404E-02    -0.50     0.40     0.40',
              '# ---', '#     initial_mass   N_pts   N_EEP   N_col   phase        type',
              f'# {initial_mass:.10E}    {n}      11     {len(RAW)}     YES    low-mass',
              '# EEPs:        1     202', '# ---',
              '# ' + ' '.join(str(i + 1) for i in range(len(RAW))),
              '# ' + ' '.join(RAW)]
    with open(path, 'w') as f:
        f.write('\n'.join(header) + '\n')
        np.savetxt(f, data, fmt='%.16E')


@pytest.fixture
def fake_eep_set(tmp_path):
    d = tmp_path / 'feh_m050_afe_p4_vvcrit0.4' / 'eeps'
    d.mkdir(parents=True)
    for m in (0.8, 1.0, 1.2):
        write_fake_eep(d / f'{int(round(m * 100)):05d}M.track.eep', m, fe_drop=0.1)
    return tmp_path / 'feh_m050_afe_p4_vvcrit0.4'


def toy_columns(m, f, a, e):
    """Every column is linear in the index, so multilinear interpolation is exact."""
    return {'Teff': 5800. + 1000. * (m - 1.) + 200. * f - 5. * (e - 202.),
            'logg': 4.45 - 0.3 * (m - 1.) - 0.005 * (e - 202.),
            'feh': f - 0.05, 'afe': a + 0. * m, 'mass': m,
            'radius': 1. + 0.01 * (e - 202.), 'logL': (m - 1.) + 0.01 * (e - 202.),
            'age': 9.5 + 0.005 * (e - 202.) - 0.5 * (m - 1.), 'dt_deep': 1e7 + 0. * m,
            '2MASS_Ks_mag': 3.3 - 2. * (m - 1.) - 0.01 * (e - 202.),
            'G_mag': 4.7 - 3. * (m - 1.) - 0.01 * (e - 202.)}


@pytest.fixture(scope='session')
def toy_interp():
    idx = pd.MultiIndex.from_product(
        [[0.8, 0.9, 1.0, 1.1, 1.2], [-0.5, 0.0, 0.5], [0.0, 0.2, 0.4], np.arange(202., 262.)],
        names=INDEX_NAMES)
    lv = [idx.get_level_values(i).to_numpy() for i in range(4)]
    df = pd.DataFrame(toy_columns(*lv), index=idx)
    return kh.StarGrid(df, name='toy').to_interpolator()


@pytest.fixture(scope='session')
def toy_models(toy_interp):
    from isofit.isofit import KiauhokuModels
    return KiauhokuModels(toy_interp)
