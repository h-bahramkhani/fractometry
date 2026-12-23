# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""Per-user files (settings, camera calibrations) and the one-time move from the pre-release name."""

import shutil
from pathlib import Path
from typing import List

HOME = Path.home()
CONFIG_PATH = HOME / ".fractometry.json"
PROFILE_DIR = HOME / ".fractometry_cameras"
LEGACY_CONFIG_PATH = HOME / ".rock_fracture_analyzer.json"
LEGACY_PROFILE_DIR = HOME / ".rock_fracture_analyzer_cameras"


def migrate_legacy_files(
    config: Path = CONFIG_PATH,
    profiles: Path = PROFILE_DIR,
    legacy_config: Path = LEGACY_CONFIG_PATH,
    legacy_profiles: Path = LEGACY_PROFILE_DIR,
) -> List[str]:
    """Copy settings and camera calibrations saved under the old name when the new ones do not exist yet.

    The old files are left in place. Returns what was copied; failures are ignored (the files are optional).
    """
    done: List[str] = []
    try:
        if not config.exists() and legacy_config.is_file():
            shutil.copy2(legacy_config, config)
            done.append(str(config))
        if not profiles.exists() and legacy_profiles.is_dir():
            shutil.copytree(legacy_profiles, profiles)
            done.append(str(profiles))
    except OSError:
        pass
    return done
