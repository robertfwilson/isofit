import itertools
import numpy as np
import pandas as pd
from isofit.bolometric import read_bc_table, build_bc_interpolator, add_absolute_mags
from isofit.constants import BC_BANDS


def write_fake_bc(path, feh, afe, bands=BC_BANDS):
    """BC linear in all axes so multilinear interpolation is exact."""
    cols = ['lgTef', 'logg', 'Fe_H', 'a_Fe', 'Av', 'Rv'] + list(bands)
    rows = []
    for t, g, av in itertools.product([3.6, 3.7, 3.8], [4.0, 4.5, 5.0], [0.0, 0.5]):
        bc = 0.1 * (t - 3.7) * 10 + 0.2 * (g - 4.5) + 0.3 * feh + 0.4 * afe + av
        rows.append([t, g, feh, afe, av, 3.1] + [bc + 0.01 * i for i in range(len(bands))])
    with open(path, 'w') as f:
        f.write('# fake\n#  filters spectra  num Av  num Rv version\n#  6 9 2 1 2\n')
        f.write('# ' + ' '.join(cols) + '\n')
        np.savetxt(f, np.array(rows), fmt='%.5f')


def make_bc_dir(tmp_path, bands=BC_BANDS, suffix='UBVRIplus'):
    for feh, afe in itertools.product([-0.5, 0.0], [0.0, 0.2]):
        write_fake_bc(tmp_path / f'feh{feh:+.2f}_afe{afe:+.1f}.{suffix}', feh, afe, bands)
    (tmp_path / f'{suffix}.txz').write_bytes(b'')        # the archive sits next to the tables and is not one
    return tmp_path


def test_read_bc_table_keeps_av0(tmp_path):
    make_bc_dir(tmp_path)
    df = read_bc_table(tmp_path / 'feh+0.00_afe+0.0.UBVRIplus')
    assert (df['Av'] == 0).all() and len(df) == 9
    assert set(BC_BANDS) <= set(df.columns)


def test_add_absolute_mags_exact_for_linear_bc(tmp_path):
    interp = build_bc_interpolator(make_bc_dir(tmp_path))
    grid = pd.DataFrame({'Teff': [10**3.75], 'logg': [4.25], 'feh': [-0.25], 'afe': [0.1], 'logL': [0.0]})
    out = add_absolute_mags(grid, interp)
    bc_ks = 0.1 * 0.5 + 0.2 * -0.25 + 0.3 * -0.25 + 0.4 * 0.1 + 0.01 * list(BC_BANDS).index('2MASS_Ks')
    assert np.isclose(out['2MASS_Ks_mag'].iloc[0], 4.74 - bc_ks)
    assert 'Teff' in out.columns and 'G_mag' in out.columns


def test_add_absolute_mags_clamps_feh_afe_but_not_logg(tmp_path):
    interp = build_bc_interpolator(make_bc_dir(tmp_path))
    grid = pd.DataFrame({'Teff': [10**3.75] * 3, 'logg': [4.25, 4.25, 6.0],
                         'feh': [0.003, 0.0, 0.0], 'afe': [0.25, 0.2, 0.2], 'logL': [0.0] * 3})
    out = add_absolute_mags(grid, interp)
    mag_cols = [m for m in BC_BANDS.values()]
    assert np.isfinite(out.loc[0, mag_cols].to_numpy(float)).all()
    assert np.allclose(out.loc[0, mag_cols].to_numpy(float), out.loc[1, mag_cols].to_numpy(float))
    assert out.loc[2, mag_cols].isna().all()
    assert out.loc[0, 'feh'] == 0.003 and out.loc[0, 'afe'] == 0.25


def test_extinction_table_is_bc_difference(tmp_path):
    from isofit.bolometric import build_extinction_interpolator
    ext = build_extinction_interpolator(make_bc_dir(tmp_path))
    assert list(ext.index_names) == ['lgTef', 'logg', 'Fe_H', 'a_Fe', 'Av']
    # fake BCs grow linearly with Av, so A = BC(0) - BC(Av) = -Av in every band, at any atmosphere
    a = np.atleast_2d(ext([np.array([3.65]), np.array([4.3]), np.array([-0.2]), np.array([0.1]),
                           np.array([0.25])], list(BC_BANDS)))
    assert np.allclose(a, -0.25)


def test_roman_bc_tables_give_mags_and_extinction(tmp_path):
    from isofit.bolometric import build_extinction_interpolator
    from isofit.constants import ROMAN_BANDS
    from isofit.isofit import MAG_TO_BC
    bc_dir = make_bc_dir(tmp_path, ROMAN_BANDS, suffix='Roman')
    grid = pd.DataFrame({'Teff': [10**3.75], 'logg': [4.25], 'feh': [-0.25], 'afe': [0.1], 'logL': [0.0]})
    out = add_absolute_mags(grid, build_bc_interpolator(bc_dir, ROMAN_BANDS), ROMAN_BANDS)
    bc_f213 = 0.1 * 0.5 + 0.2 * -0.25 + 0.3 * -0.25 + 0.4 * 0.1 + 0.01 * list(ROMAN_BANDS).index('Roman_F213')
    assert np.isclose(out['Roman_F213_mag'].iloc[0], 4.74 - bc_f213)
    assert not set(BC_BANDS.values()) & set(out.columns)
    ext = build_extinction_interpolator(bc_dir, ROMAN_BANDS)
    # KiauhokuModels.evaluate looks the table up by MIST band name
    cols = [MAG_TO_BC[k] for k in ROMAN_BANDS.values()]
    a = np.atleast_2d(ext([np.array([3.65]), np.array([4.3]), np.array([-0.2]), np.array([0.1]),
                           np.array([0.25])], cols))
    assert np.allclose(a, -0.25)
