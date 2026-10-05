import sys
from pathlib import Path

import pandas as pd


# PROJECT_ROOT = Path(r"C:\caminho\para\PIB-Nowcast").resolve()
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = PROJECT_ROOT

if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from pib_nowcast.workflow.run_pipeline import main


results = main(
    refit=True,
    save_params=True,
    export_results=True,
    update_base_data=True,
)

database = results["database"].reset_index()
news = results["news"]
forecasts = results["forecasts"]
factors = results["factors"]