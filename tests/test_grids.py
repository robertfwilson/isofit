import numpy as np
from isofit.grids import parse_set_name, read_eep_track, derive_columns, MODEL_COLS


def test_parse_set_name():
    assert parse_set_name('feh_m050_afe_p4_vvcrit0.4') == (-0.5, 0.4)
    assert parse_set_name('feh_p025_afe_m2_vvcrit0.4') == (0.25, -0.2)
    assert parse_set_name('/a/b/feh_p000_afe_p0_vvcrit0.4') == (0.0, 0.0)


def test_read_eep_track(fake_eep_set):
    mass, df = read_eep_track(fake_eep_set / 'eeps' / '00100M.track.eep')
    assert mass == 1.0
    assert df.index.name == 'eep' and df.index[0] == 1 and len(df) == 300
    assert np.isclose(df['log_Teff'].iloc[0], 3.76)


def test_derive_columns_surface_feh_and_age(fake_eep_set):
    _, df = read_eep_track(fake_eep_set / 'eeps' / '00100M.track.eep')
    out = derive_columns(df, initial_feh=-0.5, initial_afe=0.4)
    assert list(out.columns) == MODEL_COLS
    assert np.isclose(out['feh'].iloc[0], -0.5)            # fully mixed PMS row
    assert np.isclose(out['feh'].iloc[-1], -0.6)           # 0.1 dex diffusion drop
    assert np.allclose(out['afe'], 0.4)
    assert np.isclose(out['age'].iloc[-1], 10.0)           # log10(1e10)
    assert np.isclose(out['Teff'].iloc[0], 10**3.76)
    assert (out['dt_deep'] > 0).all()


from tests.conftest import write_fake_eep
from isofit.grids import load_eep_set, build_eep_grid, make_interpolator
from isofit.constants import INDEX_NAMES


def test_load_eep_set_index_and_cuts(fake_eep_set):
    df = load_eep_set(fake_eep_set, mass_max=1.1, eep_range=(202, 250))
    assert list(df.index.names) == INDEX_NAMES
    assert sorted(df.index.get_level_values('initial_mass').unique()) == [0.8, 1.0]
    eeps = df.index.get_level_values('eep')
    assert eeps.min() == 202 and eeps.max() == 250


def test_build_grid_uses_mass_intersection(tmp_path):
    for name, masses in [('feh_m050_afe_p0_vvcrit0.4', (0.8, 1.0, 1.2)),
                         ('feh_p000_afe_p0_vvcrit0.4', (0.8, 1.0))]:
        d = tmp_path / name / 'eeps'; d.mkdir(parents=True)
        for m in masses:
            write_fake_eep(d / f'{int(round(m * 100)):05d}M.track.eep', m)
    grid = build_eep_grid(tmp_path, feh_range=(-1, 1), eep_range=(202, 210), n_procs=1)
    assert sorted(grid.index.get_level_values('initial_mass').unique()) == [0.8, 1.0]
    assert grid.index.is_monotonic_increasing
    # the dropped mass must not survive as an unused (all-NaN) level in the in-memory grid
    assert list(grid.index.levels[0]) == [0.8, 1.0]
    assert list(make_interpolator(grid).index_columns[0]) == [0.8, 1.0]


def test_make_interpolator_roundtrip(tmp_path):
    for name in ('feh_m050_afe_p0_vvcrit0.4', 'feh_p000_afe_p0_vvcrit0.4',
                 'feh_m050_afe_p2_vvcrit0.4', 'feh_p000_afe_p2_vvcrit0.4'):
        d = tmp_path / name / 'eeps'; d.mkdir(parents=True)
        for m in (0.8, 1.0):
            write_fake_eep(d / f'{int(round(m * 100)):05d}M.track.eep', m)
    grid = build_eep_grid(tmp_path, feh_range=(-1, 1), eep_range=(202, 210), n_procs=1)
    interp = make_interpolator(grid)
    node = grid.loc[(1.0, 0.0, 0.2, 205)]
    val = interp([1.0, 0.0, 0.2, 205.0], ['Teff', 'age'])
    assert np.allclose(val, node[['Teff', 'age']].to_numpy())
