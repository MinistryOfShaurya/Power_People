"""
Project paths. Defaults to this file's directory.

PROJECT_DIR overrides PP_ROOT; PP_ROOT overrides the default.
"""
import os
from pathlib import Path

PROJECT_DIR = None

_here = Path(__file__).resolve().parent
_root = PROJECT_DIR or os.environ.get('PP_ROOT') or _here
ROOT_PATH = Path(os.path.expanduser(str(_root))).resolve()

ROOT = str(ROOT_PATH)
RAW  = str(ROOT_PATH / 'data_raw')         # downloaded source files, untouched
PROC = str(ROOT_PATH / 'data_processed')   # tables built by the 01-04 scripts
OUT  = str(ROOT_PATH / 'results')          # result tables (the numbers in the paper)
FIG  = str(ROOT_PATH / 'figures')          # figures
for _d in (RAW, PROC, OUT, FIG):
    os.makedirs(_d, exist_ok=True)
