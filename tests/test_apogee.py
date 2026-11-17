import numpy as np
import pandas as pd
import pytest
from isofit.apogee import (load_apogee, row_to_obs, row_ebv_max, mann_mass, mann_radius, mann_constraints,
                           add_gaia_aux, row_flags, bp_rp_excess_star, EBV_CAP, PLAX_ZP)

BASE = dict(EPIC=1, SNR=100., ASPCAPFLAGS='', TEFF=5800., TEFF_ERR=20., LOGG=4.4, LOGG_ERR=0.02,
            FE_H=0.0, FE_H_ERR=0.01, M_H=0.0, ALPHA_M=0.05, ALPHA_M_ERR=0.01, RA=150., DEC=0.,
            GAIAEDR3_SOURCE_ID=11,
            J=10.0, J_ERR=0.02, H=9.7, H_ERR=0.02, K=9.6, K_ERR=0.02,
            GAIAEDR3_PARALLAX=5.0, GAIAEDR3_PARALLAX_ERROR=0.02,
            GAIAEDR3_PHOT_G_MEAN_MAG=11.0, GAIAEDR3_PHOT_BP_MEAN_MAG=11.4, GAIAEDR3_PHOT_RP_MEAN_MAG=10.5,
            SFD_EBV=0.05)


def write_csv(tmp_path, rows):
    p = tmp_path / 'apogee.csv'
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_load_dedups_by_snr_and_drops_bad(tmp_path):
    rows = [dict(BASE, APOGEE_ID='a', SNR=50.), dict(BASE, APOGEE_ID='a', SNR=150.),
            dict(BASE, APOGEE_ID='b', ASPCAPFLAGS='STAR_BAD,COLORTE_WARN'),
            dict(BASE, APOGEE_ID='c', TEFF=np.nan)]
    df = load_apogee(write_csv(tmp_path, rows))
    assert list(df.index) == ['a'] and df.loc['a', 'SNR'] == 150.


def test_row_to_obs_keys_floors_and_zero_point(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a')]))
    obs = row_to_obs(df.loc['a'])
    assert set(obs) == {'Teff', 'logg', 'feh', 'afe', 'plax', '2MASS_J_mag', '2MASS_H_mag',
                        '2MASS_Ks_mag', 'G_mag', 'BP_mag', 'RP_mag'}
    assert np.isclose(obs['Teff'][1], np.hypot(20., max(75., 0.02 * 5800.)))
    assert np.isclose(obs['plax'][0], 5.017)
    assert np.isclose(obs['G_mag'][1], 0.01)
    assert np.isclose(obs['BP_mag'][1], 0.02) and np.isclose(obs['RP_mag'][1], 0.02)
    assert np.isclose(obs['2MASS_J_mag'][1], np.hypot(0.02, 0.03))


def test_teff_floor_scales_with_teff(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a', TEFF=6000.),
                                          dict(BASE, APOGEE_ID='b', TEFF=3500.)]))
    assert np.isclose(row_to_obs(df.loc['a'])['Teff'][1], np.hypot(20., 120.))
    assert np.isclose(row_to_obs(df.loc['b'])['Teff'][1], np.hypot(20., 75.))


def test_cool_star_gaia_bp_g_inflated(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a', TEFF=4000.)]))
    obs = row_to_obs(df.loc['a'])
    assert obs['BP_mag'][1] >= 0.1 and obs['G_mag'][1] >= 0.1
    assert np.isclose(obs['RP_mag'][1], 0.02)
    assert np.isclose(obs['2MASS_Ks_mag'][1], np.hypot(0.02, 0.03))


def test_cool_mode_drop_removes_bp_g(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a', TEFF=4000.),
                                          dict(BASE, APOGEE_ID='b', TEFF=5000.)]))
    cool, warm = row_to_obs(df.loc['a'], cool_mode='drop'), row_to_obs(df.loc['b'], cool_mode='drop')
    assert 'BP_mag' not in cool and 'G_mag' not in cool and 'RP_mag' in cool
    assert warm == row_to_obs(df.loc['b'])


def test_mann_relations_match_published_values():
    # Mann et al. (2019) n=5: M_Ks = zp = 7.5 gives log10(M) = a0 = -0.642
    assert np.isclose(mann_mass(7.5), 10**-0.642)
    # Mann et al. (2015) Table: R = 1.9515 - 0.3520 M_Ks + 0.01680 M_Ks^2
    assert np.isclose(mann_radius(6.0), 1.9515 - 0.3520 * 6.0 + 0.01680 * 36.)


def test_mann_constraints_errors_and_validity(tmp_path):
    # corrected parallax 10 mas (100 pc): K = 12.5 -> M_Ks = 7.5 (inside both relations);
    # K = 7.5 -> M_Ks = 2.5 (outside both)
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a', TEFF=3800., K=12.5,
                                               GAIAEDR3_PARALLAX=10. - 0.017),
                                          dict(BASE, APOGEE_ID='b', TEFF=3800., K=7.5,
                                               GAIAEDR3_PARALLAX=10. - 0.017)]))
    c = mann_constraints(df.loc['a'])
    assert np.isclose(c['mass'][0], 10**-0.642)
    assert 0.020 * c['mass'][0] < c['mass'][1] < 0.03 * c['mass'][0]
    assert np.isclose(c['radius'][0], mann_radius(7.5))
    assert c['radius'][1] > 0.0289 * c['radius'][0]
    assert mann_constraints(df.loc['b']) == {}


def test_cool_mode_mann_adds_mass_radius_only_for_cool(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a', TEFF=3800., K=12.5,
                                               GAIAEDR3_PARALLAX=10. - 0.017),
                                          dict(BASE, APOGEE_ID='b', TEFF=5000., K=12.5,
                                               GAIAEDR3_PARALLAX=10. - 0.017)]))
    cool = row_to_obs(df.loc['a'], cool_mode='mann')
    assert 'mass' in cool and 'radius' in cool
    assert cool['BP_mag'][1] >= 0.1                         # default inflation still applied
    assert 'mass' not in row_to_obs(df.loc['b'], cool_mode='mann')


def test_cool_mode_unknown_raises(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a')]))
    with pytest.raises(ValueError):
        row_to_obs(df.loc['a'], cool_mode='nope')


def test_row_to_obs_drops_sentinels_and_bad_parallax(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a', K=99.999, H_ERR=8.9,
                                               GAIAEDR3_PARALLAX=-0.3)]))
    obs = row_to_obs(df.loc['a'])
    assert '2MASS_Ks_mag' not in obs and '2MASS_H_mag' not in obs and 'plax' not in obs


def test_row_ebv_max(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a', SFD_EBV=0.001),
                                          dict(BASE, APOGEE_ID='b', SFD_EBV=0.5),
                                          dict(BASE, APOGEE_ID='c', SFD_EBV=np.nan),
                                          dict(BASE, APOGEE_ID='d', SFD_EBV=20.)]))
    assert row_ebv_max(df.loc['a']) == 0.02
    assert np.isclose(row_ebv_max(df.loc['b']), 0.6)
    assert row_ebv_max(df.loc['c']) == 1.0
    assert np.isclose(row_ebv_max(df.loc['d']), EBV_CAP)        # MIST BC tables end at A_V = 6


def test_afe_converted_from_alpha_m(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a', M_H=0.10, FE_H=0.05, ALPHA_M=0.20),
                                          dict(BASE, APOGEE_ID='b', M_H=np.nan)]))
    obs = row_to_obs(df.loc['a'])
    assert np.isclose(obs['afe'][0], 0.25)
    assert np.isclose(obs['afe'][1], np.hypot(0.01, 0.03))
    assert 'afe' not in row_to_obs(df.loc['b'])


def gaia_aux(**kw):
    row = dict(source_id=11, phot_g_mean_mag=12.0, nu_eff_used_in_astrometry=1.55, pseudocolour=np.nan,
               ecl_lat=20., astrometric_params_solved=31, ruwe=1.0, phot_bp_rp_excess_factor=1.20,
               bp_rp=0.8, phot_g_mean_flux_over_error=2000., phot_bp_mean_flux_over_error=1000.,
               phot_rp_mean_flux_over_error=1000.)
    row.update(kw)
    return pd.DataFrame([row])


def test_gaia_aux_zero_point_and_errors(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a')]))
    good = add_gaia_aux(df, gaia_aux())
    from zero_point import zpt
    zpt.load_tables()
    expect = zpt.get_zpt(np.array([12.0]), np.array([1.55]), np.array([-999.]), np.array([20.]), np.array([31]))[0]
    assert good.loc['a', 'PLAX_ZP_SRC'] == 'L21' and np.isclose(good.loc['a', 'PLAX_ZP'], expect)
    obs = row_to_obs(good.loc['a'])
    assert np.isclose(obs['plax'][0], 5.0 - expect)
    assert np.isclose(obs['G_mag'][1], np.hypot(2.5 / np.log(10.) / 2000., 0.01))

    outside = add_gaia_aux(df, gaia_aux(nu_eff_used_in_astrometry=2.5))   # outside the L21 validity range
    assert outside.loc['a', 'PLAX_ZP_SRC'] == 'global' and outside.loc['a', 'PLAX_ZP'] == PLAX_ZP
    missing = add_gaia_aux(df, gaia_aux(source_id=99))                     # no match
    assert missing.loc['a', 'PLAX_ZP'] == PLAX_ZP
    assert np.isclose(row_to_obs(missing.loc['a'])['G_mag'][1], 0.01)


def test_row_flags(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a'),
                                          dict(BASE, APOGEE_ID='b', RA=246.5, DEC=-24.4)]))   # rho Oph
    ok = add_gaia_aux(df, gaia_aux(phot_bp_rp_excess_factor=float(1.162004 + 0.011464 * 0.8 + 0.049255 * 0.64
                                                                   - 0.005879 * 0.512)))
    f = row_flags(ok.loc['a'])
    assert f == {'flag_ruwe': False, 'flag_rv_variable': False, 'flag_bp_rp_excess': False,
                 'flag_young_field': False}
    assert row_flags(ok.loc['b'])['flag_young_field']
    bad = add_gaia_aux(df, gaia_aux(ruwe=2.0, phot_bp_rp_excess_factor=1.6))
    f = row_flags(bad.loc['a'])
    assert f['flag_ruwe'] and f['flag_bp_rp_excess']
    assert np.isclose(bp_rp_excess_star(1.154360, 0.0), 0.0)


def test_rv_variable_flag_needs_two_visits(tmp_path):
    df = load_apogee(write_csv(tmp_path, [dict(BASE, APOGEE_ID='a', NVISITS=3, VSCATTER=2.5),
                                          dict(BASE, APOGEE_ID='b', NVISITS=1, VSCATTER=2.5),
                                          dict(BASE, APOGEE_ID='c', NVISITS=4, VSCATTER=0.3)]))
    assert row_flags(df.loc['a'])['flag_rv_variable']
    assert not row_flags(df.loc['b'])['flag_rv_variable']      # single visit: scatter undefined
    assert not row_flags(df.loc['c'])['flag_rv_variable']
