import argparse
from pathlib import Path

import pandas as pd

from isofit.apogee import load_apogee, row_to_obs, row_ebv_max, row_flags, COOL_MODES, COOL_TEFF
from isofit.batch import run_catalog, combine


def main():
    p = argparse.ArgumentParser(description='Fit APOGEE x K2 stars with isofit')
    p.add_argument('--csv', default='k2_apogee_stellar.csv')
    p.add_argument('--gaia-aux', default='data/gaia_edr3_aux.parquet',
                   help='Gaia DR3 auxiliary table from scripts/fetch_gaia.py ("none" to use the global '
                        'parallax zero point and floor-only Gaia errors)')
    p.add_argument('--grid', default='cache/v2/mist_apogee_interpolator.pkl')
    p.add_argument('--out', default='results/run2')
    p.add_argument('--nprocs', type=int, default=10)
    p.add_argument('--chunk', type=int, default=200)
    p.add_argument('--limit', type=int, default=None, help='fit only a random subset of N stars')
    p.add_argument('--teff-max', type=float, default=None, help='fit only stars with APOGEE TEFF below this (K)')
    p.add_argument('--young-only', action='store_true', help='fit only stars with flag_young_field')
    p.add_argument('--ids', default=None, help='file with APOGEE_IDs (one per line) to add to the selection')
    p.add_argument('--seed', type=int, default=0,
                   help='random state for --limit sampling and base seed of the per-star MCMC seeds')
    p.add_argument('--nwalkers', type=int, default=32)
    p.add_argument('--nsteps', type=int, default=3000)
    p.add_argument('--ndiscard', type=int, default=1000)
    p.add_argument('--thin', type=int, default=10)
    p.add_argument('--moves', choices=['stretch', 'de'], default='stretch',
                   help='emcee moves: stretch (default) or de (0.8 DEMove + 0.2 DESnookerMove)')
    p.add_argument('--cool-mode', choices=COOL_MODES, default='inflate',
                   help='treatment of stars below {:.0f} K: inflate BP/G errors (default), drop BP/G '
                        '(production), or mann (experimental)'.format(COOL_TEFF))
    args = p.parse_args()

    gaia_aux = None if args.gaia_aux.lower() == 'none' else args.gaia_aux
    cat = load_apogee(args.csv, gaia_aux=gaia_aux)
    flags = pd.DataFrame([row_flags(r) for _, r in cat.iterrows()], index=cat.index)

    if args.young_only or args.ids:
        keep = flags['flag_young_field'] if args.young_only else pd.Series(False, index=cat.index)
        if args.ids:
            ids = set(Path(args.ids).read_text().split())
            keep = keep | cat.index.isin(ids)
        cat = cat[keep]
    if args.teff_max is not None:
        cat = cat[cat['TEFF'] < args.teff_max]
    if args.limit:
        cat = cat.sample(args.limit, random_state=args.seed)
    stars = pd.DataFrame({'obs': [row_to_obs(r, cool_mode=args.cool_mode) for _, r in cat.iterrows()],
                          'ebv_max': [row_ebv_max(r) for _, r in cat.iterrows()]}, index=cat.index)

    run_catalog(stars, args.grid, args.out, chunk_size=args.chunk, n_procs=args.nprocs,
                mcmc_kwargs=dict(nwalkers=args.nwalkers, nsteps=args.nsteps,
                                 ndiscard=args.ndiscard, thin=args.thin, moves=args.moves),
                base_seed=args.seed,
                obs_settings={'cool_mode': args.cool_mode, 'gaia_aux': gaia_aux, 'grid': args.grid})

    # input-level flags and parallax zero points, for scripts/make_catalog.py
    extra = [c for c in ('PLAX_ZP', 'PLAX_ZP_SRC', 'GDR3_ruwe') if c in cat.columns]
    flags.loc[cat.index].join(cat[extra]).to_csv(Path(args.out) / 'input_flags.csv')

    summary = combine(args.out)
    failed = summary.loc[summary['status'] != 'ok', 'APOGEE_ID']
    (Path(args.out) / 'failed_ids.txt').write_text(''.join(i + '\n' for i in failed))
    print(summary['status'].value_counts())


if __name__ == '__main__':
    main()
