import numpy as np

# Order of the MCMC parameter vector
THETA_NAMES = ['initial_mass', 'initial_feh', 'initial_afe', 'eep', 'plax', 'ebv']

# Order of the kiauhoku model-grid MultiIndex
INDEX_NAMES = ['initial_mass', 'initial_feh', 'initial_afe', 'eep']

# Maximum allowed log10(age/yr)
AGE_LIM = np.log10(15e9)

# MIST BC table column -> isofit magnitude key (keys understood by isofit.extinction)
BC_BANDS = {
    '2MASS_J': '2MASS_J_mag',
    '2MASS_H': '2MASS_H_mag',
    '2MASS_Ks': '2MASS_Ks_mag',
    'Gaia_G_EDR3': 'G_mag',
    'Gaia_BP_EDR3': 'BP_mag',
    'Gaia_RP_EDR3': 'RP_mag',
}

# MIST v2.5 Roman WFI BC table column (AB) -> isofit magnitude key (bcgrids/roman, scripts/build_grid.py --photometry roman)
ROMAN_BANDS = {b: b + '_mag' for b in ['Roman_F062', 'Roman_F087', 'Roman_F106', 'Roman_F129', 'Roman_F146',
                                       'Roman_F158', 'Roman_F184', 'Roman_F213', 'Roman_Grism', 'Roman_Prism']}

MBOL_SUN = 4.74
