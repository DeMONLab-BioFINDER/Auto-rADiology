"""CenTauR constants: flortaucipir (FTP) SUVR -> CenTauRz conversion per region and the CTRz = 2 cut-offs."""

# Flortaucipir (FTP) CenTauRz conversion, CTRz = slope * SUVR - intercept, per region, from
# Villemagne et al. 2023 (Alzheimer's & Dementia: DADM 15:e12454), Table 1 (CL-SPM
# pipeline). Only valid for SUVRs from the standard CenTauR pipeline with the CenTauR
# inferior-cerebellar reference region (confirmed for this dataset). CTRz > 2 is the
# CenTauR positivity convention, so the SUVR equivalent of CTRz = 2 is (2 + intercept) / slope.
CENTAUR_FTP_EQUATIONS = {
    "Universal": (13.63, 15.85),
    "MesialTemporal": (10.42, 12.11),
    "MetaTemporal": (12.95, 15.37),
    "TemporoParietal": (13.75, 15.92),
    "Frontal": (11.61, 13.01),
}
CENTAUR_FTP_CTRZ2_SUVR = {
    region: (2.0 + intercept) / slope for region, (slope, intercept) in CENTAUR_FTP_EQUATIONS.items()
}
