# Data provenance

All inputs needed to reproduce the fits, where they came from, and how to rebuild derived products.
SHA-256 checksums of every input file are in [data/checksums.sha256](data/checksums.sha256)
(verify with `shasum -a 256 -c data/checksums.sha256`).

| Input | Location | Source | Version / date | Tracked in git? |
|---|---|---|---|---|
| APOGEE DR17 × K2 stellar catalog | `k2_apogee_stellar.csv` | Prior work by the project team (internal cross-match of APOGEE DR17 allStar with K2 EPIC targets; 28,519 rows, 25,607 unique `APOGEE_ID`) | as received | no (team data) |
| Gaia DR3 auxiliary columns | `data/gaia_edr3_aux.parquet` | Gaia archive TAP, `gaiadr3.gaia_source`, joined on `GAIAEDR3_SOURCE_ID` (EDR3 and DR3 share source IDs and astrometry); `scripts/fetch_gaia.py` | retrieved 2026-10-24; 25,602 sources | yes |
| MIST v2.5 EEP tracks, v/v_crit = 0.4 | `eepgrids/MIST_v2.5_EEPS/*.txz` (84 files), extracted under `eepgrids/MIST_v2.5_EEPS/extracted/` | https://mist.science/data/tarballs_v2.5/eeps, downloaded with `eepgrids/download_mist_eeps.py` | MIST v2.5 (Dotter et al. 2026) | no (~26 GB) |
| MIST v2.5 bolometric corrections, UBV(RI)c + 2MASS + Gaia | `bcgrids/UBVRI_GaiaDR3_2MASS/UBVRIplus (1).txz`, extracted `bcgrids/UBVRI_GaiaDR3_2MASS/feh*_afe*.UBVRIplus` | https://mist.science (v2.5 bolometric-correction tables) | MIST v2.5 | no |
| MIST v2.5 bolometric corrections, Roman WFI (AB), 13 A_V values at R_V = 3.1 | `bcgrids/roman/RomanBC.txz`, extracted `bcgrids/roman/extracted/feh*_afe*.Roman` (75 tables) | https://mist.science (v2.5 bolometric-correction tables) | MIST v2.5 | no |
| MIST v2.5 synthetic isochrone photometry, Roman WFI (not used by the fits) | `isochronegrids/roman/Roman.txz`, extracted `isochronegrids/roman/extracted/*.iso.Roman` | https://mist.science (v2.5 isochrones, Roman) | MIST v2.5 | no (~6 GB extracted) |
| MIST v2.5 synthetic isochrone photometry (validation only) | `syntheticphotometrygrids/UBVRIplus.txz`, extracted `*.iso.UBVRIplus` | https://mist.science (v2.5 isochrones, UBVRIplus) | MIST v2.5 | no |
| MIST v2.5 isochrones (not used by the fits) | `isochronegrids/MIST_v2.5_vvcrit0.4_full_isos.txz` | https://mist.science | MIST v2.5 | no |
| Interferometric benchmark dwarfs | `data/benchmarks/` | VizieR (Boyajian et al. 2012, 2013) cross-matched to Gaia DR3 and 2MASS; see `data/benchmarks/README.md` | retrieved 2026-10-24 | yes |

## Derived products (rebuild, do not edit)

| Product | Command |
|---|---|
| `cache/v2/mist_apogee_interpolator.pkl` (+ `_eep.pqt`): EEP 202–605 grid with absolute magnitudes and the A_V-dependent extinction table | `python scripts/build_grid.py --out cache/v2 --nprocs 10` |
| `cache/v2/mist_pms_interpolator.pkl`: same, EEP 1–605 (includes the pre-main sequence) | `python scripts/build_grid.py --out cache/v2 --name mist_pms --eep-min 1 --nprocs 10` |
| `cache/v2/mist_roman_interpolator.pkl` (+ `_eep.pqt`): same tracks and index as `mist_apogee`, with absolute AB magnitudes in the 10 Roman WFI bands (`Roman_F062_mag` … `Roman_F213_mag`, `Roman_Grism_mag`, `Roman_Prism_mag`) instead of 2MASS/Gaia, and the A_V-dependent extinction table from the Roman BC tables | `python scripts/build_grid.py --photometry roman --out cache/v2 --nprocs 10` |
| `results/<run>/` fits | see README "Usage"; `manifest.json` in each run records the exact settings, star-set hash, grid and Gaia table |

## Software versions used for the published run

Python 3.12, kiauhoku 2.1.2, emcee 3.1.6, gaiadr3-zeropoint 0.1.0, astroquery 0.4.12.dev, pandas, numpy, numba
(see `pyproject.toml`).
