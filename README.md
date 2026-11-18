# isofit

`isofit` provides tools for interpolating stellar model grids and fitting
stellar observations to those models.

## Installation

Install the project and its dependencies from the repository root:

```bash
python -m pip install .
```

The model-fitting classes are in `isofit.isofit`; grid construction is in `isofit.grids` and
`isofit.bolometric`; batch fitting is in `isofit.batch`. Data sources and checksums are listed in
[DATA.md](DATA.md). A worked example is in
[examples/isofit_tutorial_single_star_simulated.ipynb](examples/isofit_tutorial_single_star_simulated.ipynb).

## Usage

Build the MIST grid used by the fit, then fit a single star. This follows section 6 of the worked
example notebook (BOI-1, an early M dwarf).

```bash
# MIST v2.5 grid with the default 2MASS/Gaia photometry; writes cache/mist_gaiadr3_interpolator.pkl
python scripts/build_grid.py --name mist_gaiadr3 --out cache --nprocs 10
```

```python
from isofit.isofit import KiauhokuModels, SingleStar

models = KiauhokuModels.from_file('cache/mist_gaiadr3_interpolator.pkl')

# (value, 1-sigma error) for each observable; feh and afe are priors where no measurement exists
boi1_obs = {
    'G_mag':       (17.806263, 0.0101),
    'BP_mag':      (18.852783, 0.0501),
    'RP_mag':      (16.720047, 0.0227),
    'plax':        (1.699532 - 0.017, 0.083085),
    '2MASS_J_mag': (15.120, 0.103),
    '2MASS_H_mag': (14.543, 0.109),
    '2MASS_Ks_mag': (14.432, 0.101),
    'feh':         (0.0, 0.5),
    'afe':         (0.0, 0.25),
}

star = SingleStar(boi1_obs, models, ebv_max=0.02)
post = star.run_mcmc_fit(nwalkers=32, nsteps=15_000, ndiscard=5_000, thin=10, moves='de', seed=1)
print('samples:', post.shape)
print(star.diagnostics)

phys = star.get_physical_posterior()   # mass, radius, Teff, logg, age, distance, ...
```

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
- **Binaries** are fit as single stars. `flag_ruwe` (Gaia RUWE > 1.4) and `flag_rv_variable`
  (radial-velocity scatter > 1 km/s over >= 2 visits) mark likely binaries, whose radii are biased high.
- **NaN cells.** kiauhoku's multilinear interpolation evaluates to NaN in any cell touching a NaN
  grid corner; such points get posterior -inf, which carves holes near grid gaps and edges.
- **Cool dwarfs (radii).** Model radii of cool dwarfs are ~6% smaller than the Mann et al. (2015) empirical relation (a known
  model deficiency); the release catalog carries `radius_mann`, which is recommended below 4500 K.
