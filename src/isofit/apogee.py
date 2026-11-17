import numpy as np
import pandas as pd

PLAX_ZP = -0.017   # mas; Lindegren et al. (2021) global Gaia EDR3 offset, used where the L21 recipe is undefined
                   # (corrected parallax = plax - zero point)

# Error floors added in quadrature. Gaia magnitude errors come from the flux-over-error columns of the
# Gaia auxiliary table when available (load_apogee(..., gaia_aux=...)); otherwise the floor is the error.
# The Teff floor is max(FLOORS['Teff'], TEFF_FRAC_FLOOR * Teff)
FLOORS = {'Teff': 75., 'logg': 0.05, 'feh': 0.05, 'afe': 0.03,
          '2MASS_J_mag': 0.03, '2MASS_H_mag': 0.03, '2MASS_Ks_mag': 0.03,
          'G_mag': 0.01, 'BP_mag': 0.02, 'RP_mag': 0.02}
TEFF_FRAC_FLOOR = 0.02

# MIST BP/G do not reproduce M/K-dwarf photometry. Below COOL_TEFF, cool_mode chooses the treatment:
#   'inflate': BP/G errors are at least COOL_GAIA_ERR (mag)
#   'drop':    BP/G are not used (production setting)
#   'mann':    EXPERIMENTAL. As 'inflate', plus empirical mass and radius from M_Ks (see mann_constraints).
#              These reuse the Ks and parallax already in the likelihood; acceptable only because the
#              relations' intrinsic scatter (2-3%) dominates the shared measurement error.
COOL_TEFF = 4500.
COOL_GAIA_ERR = 0.1
COOL_MODES = ('inflate', 'drop', 'mann')

# Mann et al. (2019, ApJ 871, 63) Table 6, n=5: log10(M/Msun) = sum a_i (M_Ks - 7.5)^i, 2.0% intrinsic scatter.
# Recommended range 4.5 < M_Ks < 10.5
MANN19_COEFFS = (-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4)
MANN19_ZP = 7.5
MANN19_SCATTER = 0.020
MANN19_RANGE = (4.5, 10.5)

# Mann et al. (2015, ApJ 804, 64) Table 1: R/Rsun = a + b M_Ks + c M_Ks^2, 2.89% scatter, valid 4.6 < M_Ks < 9.8
MANN15_COEFFS = (1.9515, -0.3520, 0.01680)
MANN15_SCATTER = 0.0289
MANN15_RANGE = (4.6, 9.8)

# obs key -> (value column, error column or None). 'afe' is handled separately (see row_to_obs).
COLUMNS = {'Teff': ('TEFF', 'TEFF_ERR'), 'logg': ('LOGG', 'LOGG_ERR'),
           'feh': ('FE_H', 'FE_H_ERR'),
           '2MASS_J_mag': ('J', 'J_ERR'), '2MASS_H_mag': ('H', 'H_ERR'), '2MASS_Ks_mag': ('K', 'K_ERR'),
           'G_mag': ('GAIAEDR3_PHOT_G_MEAN_MAG', 'G_ERR'), 'BP_mag': ('GAIAEDR3_PHOT_BP_MEAN_MAG', 'BP_ERR'),
           'RP_mag': ('GAIAEDR3_PHOT_RP_MEAN_MAG', 'RP_ERR')}

GAIA_MAGS = ('G_mag', 'BP_mag', 'RP_mag')

MAX_MAG_ERR = 0.2

# MIST BC tables extend to A_V = 6 at R_V = 3.1, so E(B-V) is capped at 6 / 3.1
EBV_CAP = 6.0 / 3.1

# Sky boxes (RA, Dec in degrees) around young (pre-main-sequence-bearing) regions observed by K2:
# Taurus-Auriga / Pleiades (C4, C13) and Upper Scorpius / rho Ophiuchi (C2, C15)
YOUNG_FIELDS = {'Taurus': ((55., 76.), (14., 32.)),
                'UpperSco-rhoOph': ((235., 252.), (-30., -15.))}

RUWE_MAX = 1.4

# APOGEE multi-epoch radial-velocity scatter above which a star is flagged as RV variable (km/s);
# conservative relative to the ~0.1-0.3 km/s single-visit precision for dwarfs
VSCATTER_MAX = 1.0

# Gaia auxiliary-table columns (scripts/fetch_gaia.py) carried into the catalog, prefixed GDR3_
GAIA_AUX_COLUMNS = ['phot_g_mean_mag', 'nu_eff_used_in_astrometry', 'pseudocolour', 'ecl_lat',
                    'astrometric_params_solved', 'ruwe', 'phot_bp_rp_excess_factor', 'bp_rp',
                    'phot_g_mean_flux_over_error', 'phot_bp_mean_flux_over_error', 'phot_rp_mean_flux_over_error']


def load_apogee(path, gaia_aux=None):
    ''' Clean catalog, one row per APOGEE_ID. With gaia_aux (path to the scripts/fetch_gaia.py parquet)
        it adds per-source parallax zero points (PLAX_ZP), Gaia magnitude errors and quality columns. '''
    df = pd.read_csv(path, low_memory=False)
    df = df.dropna(subset=['TEFF', 'LOGG', 'FE_H'])
    df = df[~df['ASPCAPFLAGS'].fillna('').str.contains('STAR_BAD')]
    df = df.sort_values('SNR', ascending=False).drop_duplicates('APOGEE_ID')
    df = df.set_index('APOGEE_ID').sort_index()
    if gaia_aux is not None:
        df = add_gaia_aux(df, pd.read_parquet(gaia_aux))
    return df


def add_gaia_aux(df, aux):
    aux = aux.drop_duplicates('source_id').set_index('source_id')[GAIA_AUX_COLUMNS].add_prefix('GDR3_')
    sid = df['GAIAEDR3_SOURCE_ID'].fillna(-1).astype(np.int64)
    gaia = aux.reindex(sid.to_numpy())
    gaia.index = df.index

    zp, src = lindegren_zero_point(gaia)
    new = {'PLAX_ZP': zp, 'PLAX_ZP_SRC': src}
    for band, foe in (('G', 'GDR3_phot_g_mean_flux_over_error'), ('BP', 'GDR3_phot_bp_mean_flux_over_error'),
                      ('RP', 'GDR3_phot_rp_mean_flux_over_error')):
        new[band + '_ERR'] = 2.5 / np.log(10.) / gaia[foe]     # NaN where unavailable -> floor only
    return pd.concat([df, gaia, pd.DataFrame(new, index=df.index)], axis=1)


def lindegren_zero_point(df):
    ''' Per-source Lindegren et al. (2021) parallax zero point (mas), with the global PLAX_ZP fallback
        outside the recipe's validity range (6 < G < 21; 1.1 < nu_eff < 1.9 for 5-parameter,
        1.24 < pseudocolour < 1.72 for 6-parameter solutions). Returns (zp, source label). '''
    from zero_point import zpt
    zpt.load_tables()
    g = df['GDR3_phot_g_mean_mag'].to_numpy(float)
    nu = df['GDR3_nu_eff_used_in_astrometry'].to_numpy(float)
    pc = df['GDR3_pseudocolour'].to_numpy(float)
    beta = df['GDR3_ecl_lat'].to_numpy(float)
    sol = df['GDR3_astrometric_params_solved'].to_numpy(float)

    five, six = sol == 31, sol == 95
    ok = (g > 6.) & (g < 21.) & np.isfinite(beta) & (
        (five & (nu > 1.1) & (nu < 1.9)) | (six & (pc > 1.24) & (pc < 1.72)))
    zp = np.full(len(df), PLAX_ZP)
    if ok.any():
        zp[ok] = zpt.get_zpt(g[ok], np.where(five[ok], nu[ok], -999.), np.where(six[ok], pc[ok], -999.),
                             beta[ok], sol[ok].astype(int), _warnings=False)
    return zp, np.where(ok, 'L21', 'global')


def bp_rp_excess_star(c, bp_rp):
    ''' Riello et al. (2021) corrected BP/RP flux excess C* (their Eq. 6 and Table 2) '''
    x = np.asarray(bp_rp, dtype=float)
    f = np.where(x < 0.5, 1.154360 + 0.033772 * x + 0.032277 * x**2,
                 np.where(x < 4.0, 1.162004 + 0.011464 * x + 0.049255 * x**2 - 0.005879 * x**3,
                          1.057572 + 0.140537 * x))
    return np.asarray(c, dtype=float) - f


def bp_rp_excess_sigma(g):
    ''' Riello et al. (2021) Eq. 18: 1-sigma scatter of C* for well-behaved sources '''
    return 0.0059898 + 8.817481e-12 * np.asarray(g, dtype=float)**7.618399


def in_young_field(ra, dec):
    for (ra0, ra1), (de0, de1) in YOUNG_FIELDS.values():
        if ra0 <= ra <= ra1 and de0 <= dec <= de1:
            return True
    return False


def row_flags(row):
    ''' Input-level quality flags (True = caution): likely unresolved binary from Gaia astrometry (RUWE;
        sensitive to periods of ~months to decades) or from APOGEE multi-epoch RVs (VSCATTER; shorter
        periods, needs >= 2 visits), inconsistent BP/RP photometry (Riello+21 C* > 3 sigma), and location
        in a young star-forming field. '''
    ruwe = row.get('GDR3_ruwe', np.nan)
    nvis, vscat = row.get('NVISITS', np.nan), row.get('VSCATTER', np.nan)
    c, bprp, g = (row.get(k, np.nan) for k in ('GDR3_phot_bp_rp_excess_factor', 'GDR3_bp_rp',
                                                'GDR3_phot_g_mean_mag'))
    excess = bool(np.isfinite(c) and np.isfinite(bprp) and np.isfinite(g)
                  and abs(bp_rp_excess_star(c, bprp)) > 3. * bp_rp_excess_sigma(g))
    return {'flag_ruwe': bool(np.isfinite(ruwe) and ruwe > RUWE_MAX),
            'flag_rv_variable': bool(np.isfinite(nvis) and nvis >= 2 and np.isfinite(vscat) and vscat > VSCATTER_MAX),
            'flag_bp_rp_excess': excess,
            'flag_young_field': in_young_field(row['RA'], row['DEC'])}


def row_plax(row):
    ''' (corrected parallax, error) in mas, or None if unusable '''
    plax, plax_err = row['GAIAEDR3_PARALLAX'], row['GAIAEDR3_PARALLAX_ERROR']
    zp = row.get('PLAX_ZP', PLAX_ZP)
    if not np.isfinite(zp):
        zp = PLAX_ZP
    if np.isfinite(plax) and np.isfinite(plax_err) and plax > 0:
        return float(plax - zp), float(plax_err)
    return None


def mann_mass(mk):
    x = np.asarray(mk, dtype=float) - MANN19_ZP
    return 10**sum(a * x**i for i, a in enumerate(MANN19_COEFFS))


def mann_radius(mk):
    a, b, c = MANN15_COEFFS
    return a + b * mk + c * mk**2


def mann_constraints(row):
    ''' Empirical {'mass': (M, err), 'radius': (R, err)} from absolute Ks, each only inside its
        calibrated M_Ks range. Extinction in Ks is neglected (nearby dwarfs). '''
    k, k_err = row['K'], row['K_ERR']
    p = row_plax(row)
    if p is None or not (np.isfinite(k) and np.isfinite(k_err) and k < 50.):
        return {}
    plax, plax_err = p
    mk = k + 5. * np.log10(plax / 1000.) + 5.
    mk_err = np.hypot(k_err, 5. / np.log(10.) * plax_err / plax)

    out = dict()
    if MANN19_RANGE[0] < mk < MANN19_RANGE[1]:
        m = float(mann_mass(mk))
        dlnm_dmk = np.log(10.) * sum(i * a * (mk - MANN19_ZP)**(i - 1) for i, a in enumerate(MANN19_COEFFS) if i)
        out['mass'] = (m, float(m * np.hypot(MANN19_SCATTER, dlnm_dmk * mk_err)))
    if MANN15_RANGE[0] < mk < MANN15_RANGE[1]:
        r = float(mann_radius(mk))
        dr_dmk = MANN15_COEFFS[1] + 2. * MANN15_COEFFS[2] * mk
        out['radius'] = (r, float(np.hypot(MANN15_SCATTER * r, dr_dmk * mk_err)))
    return out


def row_afe(row):
    ''' APOGEE fits [alpha/M]; the models are parameterized by [alpha/Fe] = [alpha/M] + [M/H] - [Fe/H].
        The [M/H] and [Fe/H] errors (~0.01 dex, strongly correlated) are neglected. '''
    val = row['ALPHA_M'] + row['M_H'] - row['FE_H']
    err = row['ALPHA_M_ERR']
    if not (np.isfinite(val) and np.isfinite(err)):
        return None
    return float(val), float(np.hypot(err, FLOORS['afe']))


def row_to_obs(row, cool_mode='inflate'):
    if cool_mode not in COOL_MODES:
        raise ValueError('cool_mode must be one of {}, not {!r}'.format(COOL_MODES, cool_mode))
    obs = dict()
    for key, (vcol, ecol) in COLUMNS.items():
        val = row[vcol]
        if key in GAIA_MAGS:
            err = row.get(ecol, np.nan)          # Gaia errors are optional: missing -> floor only
            err = err if np.isfinite(err) else 0.
        else:
            err = row[ecol]
        if not np.isfinite(val) or not np.isfinite(err):
            continue
        if key[-4:] == '_mag' and (val > 50. or err > MAX_MAG_ERR):
            continue
        floor = FLOORS[key]
        if key == 'Teff':
            floor = max(floor, TEFF_FRAC_FLOOR * val)
        obs[key] = (float(val), float(np.hypot(err, floor)))

    afe = row_afe(row)
    if afe is not None:
        obs['afe'] = afe

    if row['TEFF'] < COOL_TEFF:
        for key in ('BP_mag', 'G_mag'):
            if key not in obs:
                continue
            if cool_mode == 'drop':
                del obs[key]
            else:
                obs[key] = (obs[key][0], max(obs[key][1], COOL_GAIA_ERR))
        if cool_mode == 'mann':
            obs.update(mann_constraints(row))

    p = row_plax(row)
    if p is not None:
        obs['plax'] = p
    return obs


def row_ebv_max(row):
    sfd = row['SFD_EBV']
    if not np.isfinite(sfd):
        return 1.0
    return float(min(max(1.2 * sfd, 0.02), EBV_CAP))
