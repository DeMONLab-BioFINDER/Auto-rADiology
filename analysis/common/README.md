# common: shared helpers

Nothing in this folder is run on its own. The scripts in the other `analysis/` folders import from it, for example:

```python
from analysis.common.style import CUSTOM_PALETTE
from analysis.common.stats import fdr_bh
```

This works once the repo is installed (`pip install -e .`, see the main [README](../../README.md)).

| Module | What is in it |
|---|---|
| [paths.py](paths.py) | `REPO` (this repo) and `PROJ` (the folder above it, where `results/` and `data/` live), and helpers that find the demographics and prediction files of a run. Use these instead of counting folders up from a script's own location. |
| [style.py](style.py) | Colours, fonts, axis styling, saving figures, and the standard wording for labels (e.g. "Model − / Read +"). |
| [stats.py](stats.py) | FDR correction, Wilson confidence intervals, bootstrap AUC, regression and classification statistics, permutation tests within strata. |
| [centaur.py](centaur.py) | Converts flortaucipir SUVR to CenTauRz, and the CTRz = 2 cut-offs per region. |
| [subgroups.py](subgroups.py) | How diagnosis, age, sex and APOE are grouped for subgroup analyses. |
| [panels.py](panels.py) | Functions that draw the figures (ROC curves, scatter plots, confusion matrices and so on). |
| [atlas_utils.py](atlas_utils.py) | The cortex outline (Desikan-Killiany) and the CenTauR region masks on the MNI grid, for brain figures. |

If you change something here, many scripts change with it. Run the tests afterwards (see [tests/README.md](../../tests/README.md)).
