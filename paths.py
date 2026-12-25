"""
Folders used by all scripts.

By default, the project folder is the folder that holds this file.
Set the environment variable PP_ROOT to use another folder.
If PROJECT_DIR is set below, it is used instead of PP_ROOT and the default.
"""
import os
from pathlib import Path

PROJECT_DIR = None

_here = Path(__file__).resolve().parent
_root = PROJECT_DIR or os.environ.get('PP_ROOT') or _here
ROOT_PATH = Path(os.path.expanduser(str(_root))).resolve()

ROOT = str(ROOT_PATH)
RAW  = str(ROOT_PATH / 'data_raw')         # the downloaded source files, kept unchanged
PROC = str(ROOT_PATH / 'data_processed')   # the tables built by the scripts and by hand
OUT  = str(ROOT_PATH / 'results')          # the result tables, which hold the numbers in the paper
FIG  = str(ROOT_PATH / 'figures')          # the figures
# Create the folders that do not exist yet.
for _d in (RAW, PROC, OUT, FIG):
    os.makedirs(_d, exist_ok=True)
