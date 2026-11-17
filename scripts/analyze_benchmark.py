import argparse

import numpy as np
import pandas as pd

from isofit.apogee import load_apogee, row_to_obs, mann_constraints

TEFF_BINS = [3500, 4500, 5000, 5500, 6500]

# summary column -> (obs key used for the error, APOGEE value column)
RESID = {'Teff': ('Teff', 'TEFF'), 'logg': ('logg', 'LOGG'), 'feh': ('feh', 'FE_H')}


def residuals(summary, cat):
    ''' (fit - APOGEE) / APOGEE error, with the error floors applied by row_to_obs '''
    ok = summary[summary['status'] == 'ok']
    m = ok.merge(cat[[c for _, c in RESID.values()]], left_on='APOGEE_ID', right_index=True, how='inner')
    obs = [row_to_obs(cat.loc[i]) for i in m['APOGEE_ID']]
    for col, (key, acol) in RESID.items():
        err = np.array([o[key][1] if key in o else np.nan for o in obs])
        m['r_' + col] = (m[col] - m[acol]) / err
    m['logg_err'] = 0.5 * (m['logg_E'] - m['logg_e'])
    return m


def main():
    p = argparse.ArgumentParser(description='Summarize a fit_apogee.py benchmark run against APOGEE')
    p.add_argument('--summary', required=True, help='path/to/summary_all.csv')
    p.add_argument('--csv', default='k2_apogee_stellar.csv')
    p.add_argument('--nstars', type=int, default=25607, help='catalog size for the runtime projection')
    p.add_argument('--nprocs', type=int, default=10, help='worker count for the runtime projection')
    args = p.parse_args()

    # error rows leave the flag/converged columns empty, so read without per-chunk dtype guessing
    s = pd.read_csv(args.summary, low_memory=False)
    print('status counts:', s['status'].value_counts().to_dict())
    med_rt = s['runtime_s'].median()
    print('median runtime_s: {:.1f}  -> projected {:.1f} h for {} stars on {} procs'.format(
        med_rt, med_rt * args.nstars / args.nprocs / 3600., args.nstars, args.nprocs))

    ok = s[s['status'] == 'ok']
    print('median acceptance: {:.3f}'.format(ok['acceptance'].median()))
    print('median tau_max: {:.1f}'.format(ok['tau_max'].median()))
    print('converged fraction: {:.3f}'.format(ok['converged'].astype(bool).mean()))
    if 'ess' in ok:
        print('median ESS: {:.0f}'.format(ok['ess'].median()))
    flags = [c for c in ok.columns if c.startswith('flag_')]
    if flags:
        print('flag fractions:', {c: round(float(ok[c].astype(bool).mean()), 3) for c in flags})

    m = residuals(s, load_apogee(args.csv))
    print('matched to APOGEE: {}'.format(len(m)))
    print('median normalized residual: Teff {:.3f}  logg {:.3f}  feh {:.3f}'.format(
        m['r_Teff'].median(), m['r_logg'].median(), m['r_feh'].median()))
    print('median |normalized residual|: Teff {:.3f}  logg {:.3f}  feh {:.3f}'.format(
        m['r_Teff'].abs().median(), m['r_logg'].abs().median(), m['r_feh'].abs().median()))
    print('median posterior logg error: {:.4f}'.format(m['logg_err'].median()))

    m['teff_bin'] = pd.cut(m['TEFF'], TEFF_BINS, right=False)    # [3500, 4500) matches apogee.COOL_TEFF
    table = m.groupby('teff_bin', observed=False).agg(
        n=('r_Teff', 'size'), r_Teff=('r_Teff', 'median'), r_logg=('r_logg', 'median'),
        r_feh=('r_feh', 'median'), logg_err=('logg_err', 'median'))
    print(table.round(3).to_string())

    mann = mann_comparison(m, load_apogee(args.csv))
    for q in ('mass', 'radius'):
        sel = mann['frac_' + q].notna()
        if sel.any():
            print('vs Mann {}: n={}  median (fit-Mann)/Mann {:+.3f}  median |.| {:.3f}  '
                  'median (fit-Mann)/sigma_Mann {:+.2f}  median fit_err/Mann {:.3f}'.format(
                      q, int(sel.sum()), mann.loc[sel, 'frac_' + q].median(), mann.loc[sel, 'frac_' + q].abs().median(),
                      mann.loc[sel, 'r_' + q].median(), mann.loc[sel, 'err_' + q].median()))


def mann_comparison(m, cat):
    ''' posterior median mass/radius vs the Mann et al. (2019/2015) M_Ks relations, inside their ranges '''
    out = pd.DataFrame(index=m.index)
    cons = [mann_constraints(cat.loc[i]) for i in m['APOGEE_ID']]
    for q in ('mass', 'radius'):
        val = np.array([c[q][0] if q in c else np.nan for c in cons])
        sig = np.array([c[q][1] if q in c else np.nan for c in cons])
        out['frac_' + q] = (m[q].to_numpy() - val) / val
        out['r_' + q] = (m[q].to_numpy() - val) / sig
        out['err_' + q] = 0.5 * (m[q + '_E'] - m[q + '_e']).to_numpy() / val
    return out


if __name__ == '__main__':
    main()
