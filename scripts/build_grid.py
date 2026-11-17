import argparse
from pathlib import Path

from isofit.bolometric import build_bc_interpolator, build_extinction_interpolator, add_absolute_mags
from isofit.constants import BC_BANDS, ROMAN_BANDS
from isofit.grids import build_eep_grid, make_interpolator

# --photometry -> (default BC table directory, BC table column -> isofit magnitude key)
PHOTOMETRY = {'gaiadr3': ('bcgrids/UBVRI_GaiaDR3_2MASS', BC_BANDS),
              'roman': ('bcgrids/roman/extracted', ROMAN_BANDS)}


def main():
    p = argparse.ArgumentParser(description='Build the kiauhoku MIST grid used by isofit')
    p.add_argument('--photometry', choices=sorted(PHOTOMETRY), default='gaiadr3',
                   help='gaiadr3: 2MASS + Gaia (Vega); roman: Roman WFI (AB)')
    p.add_argument('--eep-root', default='eepgrids/MIST_v2.5_EEPS/extracted')
    p.add_argument('--bc-dir', default=None, help='MIST BC tables (default depends on --photometry)')
    p.add_argument('--out', default='cache')
    p.add_argument('--name', default=None, help='output file prefix (default mist_<photometry>)')
    p.add_argument('--eep-min', type=int, default=202,
                   help='first EEP (202 = ZAMS; 1 includes the pre-main sequence)')
    p.add_argument('--eep-max', type=int, default=707, help='last EEP (707 = TAHeB; Terminal-Age He Burning)')
    p.add_argument('--nprocs', type=int, default=8)
    args = p.parse_args()
    bc_dir, bands = PHOTOMETRY[args.photometry]
    bc_dir = args.bc_dir or bc_dir
    name = args.name or 'mist_{}'.format(args.photometry)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    grid = build_eep_grid(args.eep_root, eep_range=(args.eep_min, args.eep_max), n_procs=args.nprocs)
    grid = add_absolute_mags(grid, build_bc_interpolator(bc_dir, bands), bands)
    print('{} grid rows, columns: {}'.format(len(grid), list(grid.columns)))
    print('NaN fraction per magnitude:', grid.filter(like='_mag').isna().mean().round(4).to_dict())
    grid.to_parquet(out / '{}_eep.pqt'.format(name))

    interp = make_interpolator(grid, name='mist_v2.5_{}'.format(args.photometry))
    # stored on the pickle so KiauhokuModels.from_file picks up the A_V-dependent extinction automatically
    interp.extinction = build_extinction_interpolator(bc_dir, bands)
    interp.to_pickle(path=str(out / '{}_interpolator.pkl'.format(name)))


if __name__ == '__main__':
    main()
