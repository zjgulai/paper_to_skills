#!/usr/bin/env python3
"""Remove only the root-owned temporary B5 key generation directory."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat


TARGET = Path("/opt/paper2skills/releases/p0-6i-b5-20260814T102750Z/runtime/generated")


def main() -> int:
    if os.geteuid() != 0:
        raise SystemExit("root_required")
    metadata = TARGET.lstat()
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
        raise SystemExit("generated_target_invalid")
    allowed = {
        "portal/portal-session-secret.txt",
        "portal/portal-private-keys.json",
        "portal/subject-keys.json",
        "portal/role-directory.json",
        "p2s/p2s-public-keys.json",
        "p2s/role-directory.json",
    }
    actual = {
        str(path.relative_to(TARGET))
        for path in TARGET.rglob("*")
        if path.is_file()
    }
    if actual != allowed:
        raise SystemExit("generated_member_set_drift")
    shutil.rmtree(TARGET)
    print(json.dumps({"temporary_generated_material_removed": True, "target": str(TARGET)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
