import pytest
import numpy as np
from tests.conftest import toy_columns
from isofit.isofit import extinction


def test_evaluate_values_exact(toy_models):
    theta = np.array([[1.05, 0.1, 0.1, 230.5, 5.0, 0.0],
                      [0.85, -0.2, 0.3, 210.0, 2.0, 0.1]])
    out = toy_models.evaluate(theta, ['Teff', 'logg', 'age'])
    expect = toy_columns(theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3])
    assert np.allclose(out[:, 0], expect['Teff'])
    assert np.allclose(out[:, 2], expect['age'])


def test_evaluate_apparent_mags(toy_models):
    theta = np.array([[1.0, 0.0, 0.0, 220.0, 10.0, 0.05]])     # 100 pc -> d_mod = 5
    out = toy_models.evaluate(theta, ['2MASS_Ks_mag'])
    absmag = toy_columns(1.0, 0.0, 0.0, 220.0)['2MASS_Ks_mag']
    assert np.isclose(out[0, 0], absmag + 5.0 + extinction('2MASS_Ks_mag', 0.05))


def test_off_grid_is_nan(toy_models):
    out = toy_models.evaluate(np.array([[5.0, 0.0, 0.0, 220.0, 10.0, 0.0]]), ['Teff'])
    assert np.isnan(out[0, 0])


def test_nodes_table(toy_models):
    nodes = toy_models.nodes
    assert len(nodes) == 5 * 3 * 3 * 60
    assert {'initial_mass', 'eep', 'Teff', '2MASS_Ks_mag'} <= set(nodes.columns)


def test_interpolate_dataframe(toy_models):
    df = toy_models.interpolate(np.array([[1.0, 0.0, 0.0, 220.0, 10.0, 0.0]] * 3))
    assert len(df) == 3 and 'Teff' in df.columns


@pytest.mark.parametrize('idx,edge', [(0, 1.2), (1, 0.5), (2, 0.4), (3, 261.0)])
def test_upper_edge_is_finite(toy_models, idx, edge):
    theta = np.array([[1.0, 0.0, 0.0, 220.0, 10.0, 0.0]])
    theta[0, idx] = edge
    before = theta.copy()
    out = toy_models.evaluate(theta, ['Teff', 'logg', 'age'])
    expect = toy_columns(*theta[0, :4])
    for j, k in enumerate(['Teff', 'logg', 'age']):
        assert np.isfinite(out[0, j]) and np.isclose(out[0, j], expect[k], rtol=1e-6)
    assert np.array_equal(theta, before)


def test_beyond_upper_edge_is_nan(toy_models):
    out = toy_models.evaluate(np.array([[1.0, 0.5001, 0.0, 220.0, 10.0, 0.0]]), ['Teff'])
    assert np.isnan(out).all()


def test_upper_edge_not_poisoned_by_wrapped_nan_neighbour():
    # kiauhoku reads the (zero-weight) node past the axis end; flat indexing wraps it to the next afe row
    import pandas as pd
    import kiauhoku as kh
    from isofit.isofit import KiauhokuModels
    from isofit.constants import INDEX_NAMES
    idx = pd.MultiIndex.from_product(
        [[0.8, 1.0, 1.2], [-0.5, 0.0, 0.5], [0.0, 0.2], np.arange(202., 262.)], names=INDEX_NAMES)
    lv = [idx.get_level_values(i).to_numpy() for i in range(4)]
    df = pd.DataFrame(toy_columns(*lv), index=idx)
    df = df[~((lv[1] == -0.5) & (lv[2] == 0.2))]    # NaN-padded rows the wrapped read lands on
    models = KiauhokuModels(kh.StarGrid(df, name='toy2').to_interpolator())
    theta = np.array([[1.0, 0.5, 0.0, 220.0, 10.0, 0.0]])
    out = models.evaluate(theta, ['Teff'])
    assert np.isclose(out[0, 0], toy_columns(1.0, 0.5, 0.0, 220.0)['Teff'], rtol=1e-6)


def test_evaluate_uses_extinction_table(toy_interp):
    import itertools
    import pandas as pd
    from kiauhoku.utils.interp import DFInterpolator
    from isofit.isofit import KiauhokuModels
    from isofit.constants import BC_BANDS
    # A_band = k_band * Av, independent of the atmosphere, so interpolation is exact
    k = {b: 0.1 * (i + 1) for i, b in enumerate(BC_BANDS)}
    idx = pd.MultiIndex.from_tuples(list(itertools.product(
        [3.5, 3.7, 3.9], [3.5, 4.5, 5.5], [-1., 0., 1.], [-0.2, 0.6], [0., 2., 6.])),
        names=['lgTef', 'logg', 'Fe_H', 'a_Fe', 'Av'])
    av = idx.get_level_values('Av').to_numpy()
    ext = DFInterpolator(pd.DataFrame({b: k[b] * av for b in BC_BANDS}, index=idx))
    models = KiauhokuModels(toy_interp, extinction_interp=ext)

    theta = np.array([[1.0, 0.0, 0.0, 220.0, 10.0, 0.2], [0.9, 0.1, 0.2, 230.0, 5.0, 0.0]])
    out = models.evaluate(theta, ['Teff', 'G_mag', '2MASS_Ks_mag'])
    assert out.shape == (2, 3)
    dmod = 5 * np.log10(1000. / theta[:, 4]) - 5
    for j, (col, band) in enumerate([('G_mag', 'Gaia_G_EDR3'), ('2MASS_Ks_mag', '2MASS_Ks')], start=1):
        absmag = toy_columns(theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3])[col]
        assert np.allclose(out[:, j], absmag + dmod + k[band] * 3.1 * theta[:, 5])
    assert np.allclose(out[:, 0], toy_columns(theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3])['Teff'])


def test_local_hole_fraction_detects_grid_hole(toy_models):
    import pandas as pd
    import kiauhoku as kh
    from isofit.isofit import KiauhokuModels
    from isofit.constants import INDEX_NAMES
    idx = pd.MultiIndex.from_product(
        [[0.8, 0.9, 1.0, 1.1, 1.2], [-0.5, 0.0, 0.5], [0.0, 0.2, 0.4], np.arange(202., 262.)], names=INDEX_NAMES)
    lv = [idx.get_level_values(i).to_numpy() for i in range(4)]
    df = pd.DataFrame(toy_columns(*lv), index=idx)
    df.loc[(lv[0] <= 0.85) & (lv[1] == 0.5)] = np.nan        # missing low-mass tracks at high metallicity
    models = KiauhokuModels(kh.StarGrid(df, name='holey').to_interpolator())

    near = np.array([[0.95, 0.4, 0.1, 230., 5., 0.]] * 10)    # one mass cell above the hole
    far = np.array([[1.05, -0.25, 0.1, 230., 5., 0.]] * 10)
    assert models.local_hole_fraction(near) == 1.0
    assert models.local_hole_fraction(far) == 0.0
    # a point one metallicity cell from the hole also borders it
    assert models.local_hole_fraction(np.array([[0.85, -0.25, 0.1, 230., 5., 0.]])) == 1.0
    # the outer grid boundary (complete toy grid, lowest mass and metallicity cell) is not a local hole
    assert toy_models.local_hole_fraction(np.array([[0.85, -0.4, 0.05, 203., 5., 0.]])) == 0.0
