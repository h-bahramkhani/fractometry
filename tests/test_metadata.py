# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""The licence information must agree everywhere."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_apache_licence_is_declared_consistently():
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert (
        "Apache License" in lic
        and "Version 2.0, January 2004" in lic
        and "END OF TERMS AND CONDITIONS" in lic
    )
    assert "Habib Ollah Bahramkhani" in (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert re.search(r'^license = "Apache-2\.0"$', (ROOT / "pyproject.toml").read_text(), re.M)
    assert re.search(r"^license: Apache-2\.0$", (ROOT / "CITATION.cff").read_text(), re.M)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Apache License 2.0" in readme and "to be chosen" not in readme


def test_every_python_file_carries_the_spdx_header():
    missing = [
        str(f.relative_to(ROOT))
        for d in ("src", "tests", "tools")
        for f in (ROOT / d).rglob("*.py")
        if "SPDX-License-Identifier: Apache-2.0" not in f.read_text(encoding="utf-8")[:300]
    ]
    assert not missing, missing


def test_every_local_image_in_the_readme_exists():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    paths = re.findall(r"!\[[^\]]*\]\(([^)\s]+)", readme)
    local = [
        q for q in paths if not q.startswith(("http://", "https://"))
    ]  # badges are remote images
    assert local
    assert [q for q in local if not (ROOT / q).is_file()] == []
