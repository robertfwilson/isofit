# Interferometric dwarf benchmark

`interferometric_dwarfs.csv`: 87 main-sequence dwarfs with CHARA/other interferometric radii (33 B12, 54 B13).

## Sources
- **B12**: Boyajian et al. 2012, ApJ 757, 112, Table 6 (all 33 K/M dwarfs). R, Teff, [Fe/H] and the [Fe/H] reference
  come from Table 6. For stars with several radius measurements (GJ 15A, 166A, 380, 411, 699, 820A/B, 887) the paper's
  weighted-mean R and Teff are used. 18 stars have Teff < 4000 K and 21 have Teff < 4500 K; filter on `Teff_interf` as needed.
- **B13**: Boyajian et al. 2013, ApJ 771, 40, Table 3 (Angular Diameter Anthology). Kept: spectral type contains luminosity
  class V and not IV (so "IV-V", "IV" dropped), type letter F/G/K, Teff < 7000 K (A stars, lambda Boo dropped). Weighted
  means used for multiply measured stars. [Fe/H] is from Anderson & Francis 2011 (per the table note).
- VizieR J/ApJ/757/112 and J/ApJ/771/40 contain only angular diameters, photometry and fluxes, NOT the radius/Teff/[Fe/H]
  tables, so those values were parsed from the published PDFs (`parse_boyajian_tables.py`, raw output in `raw/`).
  Parsed values were spot-checked against the PDF text. Re-verify before publication use.
- The paper flags evolution only via luminosity class. Several class-V stars have large radii (R > 1.7 Rsun, e.g. HD 6210
  R=4.5, HD 21019, HD 11964, HD 10697, HD 117176, HD 195564, HD 19994) and are probably evolved; they are kept per the
  class-V rule, so consider a cut on R or log g.
- No duplicates between B12 and B13 (checked by Gaia source_id).

## Cross-matches (`build_interferometric_dwarfs.py`, `finalize_interferometric_dwarfs.py`)
- SIMBAD resolves names and gives the Gaia DR3 source_id; the row is fetched from `gaiadr3.gaia_source`. Where SIMBAD had no
  DR3 id (HD 16765, HD 131156) a 10" cone at the PM-propagated position was used and the brightest source taken.
  Gaia `ra, dec` are epoch 2016. All matches checked against Hipparcos (I/311) parallax: all within 4.9 sigma and 4.1% of
  Hipparcos except GJ 338A (Hipparcos HIP 45343 parallax is 8% off, a known binary problem).
- 2MASS (II/246): matched by designation from SIMBAD, else by position (5" cone), else for high-PM stars (GJ 412A, 820A/B, 887)
  by a PM-backpropagated 15" cone. `tmass_qual` is the 3-letter Qflg (J,H,K). Bright stars are mostly saturated (C/D/E flags).
- `feh_err` is empty (no uncertainties are given in the tables).
- `nu_eff` and `pseudocolour` are empty when not applicable (5-parameter vs 6-parameter solutions).

## Known problems
- HD 128620 (alpha Cen A): no Gaia DR3 entry and only a blended A+B 2MASS entry; row kept with Gaia/2MASS empty.
- GJ 702A/B (70 Oph) share a blended 2MASS entry; GJ 725A/B, 338A/B, 820A/B are close pairs (check RUWE and 2MASS blending).
- RUWE >= 1.4 for 20 stars (many are bright G < 4.5 stars or binaries).
