# isofit

`isofit` provides tools for interpolating stellar model grids and fitting
stellar observations to those models.

## Installation

Install the project and its dependencies from the repository root:

```bash
python -m pip install .
```

The model-fitting classes are in `isofit.isofit`; grid construction is in `isofit.grids` and
`isofit.bolometric`; catalog handling is in `isofit.apogee` and `isofit.batch`. Data sources and
checksums are listed in [DATA.md](DATA.md). A worked example is in
[examples/isofit_tutorial.ipynb](examples/isofit_tutorial.ipynb).

## Usage

Fitting the APOGEE x K2 catalog against the 4D MIST v2.5 grid. Each run directory's `manifest.json`
is the authoritative record of its settings; a run resumes only with identical settings.

```bash
# 1. Gaia DR3 auxiliary data (parallax zero-point inputs, photometric errors, RUWE) for the catalog
python scripts/fetch_gaia.py --csv k2_apogee_stellar.csv --out data/gaia_edr3_aux.parquet

# 2. grids: main sequence to RGB tip (production), and including the pre-main sequence
python scripts/build_grid.py --out cache/v2 --nprocs 10
python scripts/build_grid.py --out cache/v2 --name mist_pms --eep-min 1 --nprocs 10
#    optional: the same grid with Roman WFI magnitudes (obs keys Roman_F062_mag ... Roman_F213_mag,
#    Roman_Grism_mag, Roman_Prism_mag; AB) and the Roman A_V-dependent extinction table
python scripts/build_grid.py --photometry roman --out cache/v2 --nprocs 10

# 3. production fit (results/run3; ~9.5 h on 10 processes)
python scripts/fit_apogee.py --grid cache/v2/mist_apogee_interpolator.pkl --out results/run3 \
    --moves de --nsteps 20000 --ndiscard 4000 --thin 50 --cool-mode drop --nprocs 10

# 4. release catalog (summary + input flags + Mann et al. empirical radii for cool dwarfs
#    + flag_multimodal from the posterior samples)
python scripts/make_catalog.py --run results/run3

# diagnostic only (not used in the catalog): refit young-field stars, plus the 20 stars that failed in
# run2, with the PMS grid
python scripts/fit_apogee.py --grid cache/v2/mist_pms_interpolator.pkl --out results/run2_pms \
    --young-only --ids results/run2/failed_ids.txt \
    --moves de --nsteps 8000 --ndiscard 2000 --thin 50 --cool-mode drop --nprocs 10

# summarize any run against APOGEE (runtime, convergence, ESS, flags, normalized residuals)
python scripts/analyze_benchmark.py --summary results/run3/summary_all.csv

# compare two runs star by star
python scripts/compare_runs.py --a results/run2/summary_all.csv --b results/run3/summary_all.csv
```

Earlier runs are superseded:
- `results/run2`: same code and inputs as run3 except that `initial_guess` only searched the 200
  lowest-chi^2 grid nodes (20 stars failed; fixed in `6a1bbe1`), with
  `--nsteps 8000 --ndiscard 2000`. Its medians agree with run3 to < 0.07 sigma for 95% of stars.
- `results/run1`: run1-era code (commit `fa5dd22`), `--moves de --nsteps 8000 --ndiscard 2000 --thin 50
  --cool-mode drop`, and no Gaia auxiliary data.

### Cool-dwarf treatment (`--cool-mode`)

Below Teff = 4500 K the MIST Gaia BP and G magnitudes do not reproduce late-K/M-dwarf photometry.

- `drop` **(production)**: BP and G are not used.
- `inflate` (default): BP and G errors are at least 0.1 mag.
- `mann` (*experimental, do not use for science*): `inflate` plus the Mann et al. (2015, 2019)
  radius/mass–M_Ks relations as extra observations. These reuse the Ks and parallax already in the
  likelihood (their covariance is ignored).

Model radii of cool dwarfs are ~6% smaller than the Mann et al. (2015) empirical relation (a known
model deficiency); the release catalog carries `radius_mann`, which is recommended below 4500 K.

## Known limitations

- **MIST v2.5 source data.** The 0.10-0.45 Msun tracks stop at EEP 202 for
  ([Fe/H], [a/Fe]) = (0, +0.6), (+0.25, +0.4), (+0.25, +0.6), (+0.5, 0), (+0.5, +0.2) and
  (+0.5, +0.4), and the (+0.5, +0.6) set does not exist, so M < 0.5 Msun is unreachable for metal-
  and alpha-rich stars. `flag_local_edge` marks posteriors pressed against such holes.
- **Extinction.** Magnitudes are reddened with A_V-dependent extinction from the MIST BC tables
  (R_V = 3.1, A_V <= 6, i.e. E(B-V) <= 1.94). Interpolation between the table's A_V nodes is accurate
  to ~0.005 mag for A_V <= 2 and ~0.02-0.03 mag for 2 < A_V <= 6.
- **Pre-main-sequence stars** are outside the production grid (it starts at the ZAMS) and carry
  `flag_young_field`. A refit with the PMS grid was tested and rejected: warm field stars get trapped
  in the PMS branch, and cool dwarfs prefer it spuriously because model radii are too small.
- **Bimodal ages.** About 1.7% of stars (all warmer than 5500 K, near the turnoff) have two-peaked age
  posteriors, flagged `flag_multimodal`. Their summary medians fall between the modes; use the posterior
  samples.
- **Binaries** are fit as single stars. `flag_ruwe` (Gaia RUWE > 1.4) and `flag_rv_variable` (APOGEE
  VSCATTER > 1 km/s, >= 2 visits) mark likely binaries, whose radii are biased high.
- **NaN cells.** kiauhoku's multilinear interpolation evaluates to NaN in any cell touching a NaN
  grid corner; such points get posterior -inf, which carves holes near grid gaps and edges.
