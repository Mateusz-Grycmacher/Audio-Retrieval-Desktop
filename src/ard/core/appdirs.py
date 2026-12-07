"""Application directories (LLD §2.1, HLD §4.1).

The only place that computes application paths. The functions only compute paths;
directories are created by the code that writes into them. ``ARD_HOME`` (read at
call time) moves everything under one folder: used by tests and portable setups.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import platformdirs

APP_NAME = "AudioRetrieval"


def _ard_home() -> Path | None:
    value = os.environ.get("ARD_HOME", "")
    return Path(value).absolute() if value else None


def config_dir() -> Path:
    home = _ard_home()
    if home:
        return home / "config"
    return Path(platformdirs.user_config_dir(APP_NAME, appauthor=False, roaming=True))


def data_dir() -> Path:
    home = _ard_home()
    if home:
        return home / "data"
    return Path(platformdirs.user_data_dir(APP_NAME, appauthor=False))


def state_dir() -> Path:
    home = _ard_home()
    if home:
        return home / "state"
    return Path(platformdirs.user_state_dir(APP_NAME, appauthor=False))


def logs_dir() -> Path:
    return state_dir() / "logs"


def models_dir() -> Path:
    return data_dir() / "models"


def temp_dir() -> Path:
    home = _ard_home()
    if home:
        return home / "temp"
    return Path(tempfile.gettempdir()) / APP_NAME


def default_db_path() -> Path:
    return data_dir() / "index.db"
