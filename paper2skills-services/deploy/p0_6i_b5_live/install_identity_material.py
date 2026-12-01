#!/usr/bin/env python3
"""Install generated B5 identity files into dedicated custody directories."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pwd
import shutil
import stat


GENERATED = Path("/opt/paper2skills/releases/p0-6i-b5-20260814T102750Z/runtime/generated")
IDENTITY_ROOT = Path("/opt/paper2skills/identity")


def validate_file(path: Path) -> None:
    metadata = path.lstat()
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise SystemExit(f"generated_identity_file_invalid:{path.name}")
    if stat.S_IMODE(metadata.st_mode) != 0o600:
        raise SystemExit(f"generated_identity_mode_invalid:{path.name}")


def install_file(source: Path, target: Path, uid: int, gid: int) -> None:
    validate_file(source)
    target.write_bytes(source.read_bytes())
    os.chown(target, uid, gid)
    target.chmod(0o600)


def main() -> int:
    if os.geteuid() != 0:
        raise SystemExit("root_required")
    if IDENTITY_ROOT.exists() or IDENTITY_ROOT.is_symlink():
        raise SystemExit("identity_root_already_exists")
    portal_source = GENERATED / "portal"
    p2s_source = GENERATED / "p2s"
    expected_portal = {
        "portal-session-secret.txt",
        "portal-private-keys.json",
        "subject-keys.json",
        "role-directory.json",
    }
    expected_p2s = {"p2s-public-keys.json", "role-directory.json"}
    if {path.name for path in portal_source.iterdir()} != expected_portal:
        raise SystemExit("portal_generated_member_set_invalid")
    if {path.name for path in p2s_source.iterdir()} != expected_p2s:
        raise SystemExit("p2s_generated_member_set_invalid")
    ubuntu = pwd.getpwnam("ubuntu")
    # The parent contains only the two custody directories. 0711 allows the
    # unprivileged p2s service to traverse to its own 0700 directory without
    # allowing it to list or enter the root-owned Portal directory.
    IDENTITY_ROOT.mkdir(mode=0o711)
    os.chown(IDENTITY_ROOT, 0, 0)
    portal = IDENTITY_ROOT / "portal"
    p2s = IDENTITY_ROOT / "p2s"
    runtime = p2s / "runtime"
    portal.mkdir(mode=0o700)
    p2s.mkdir(mode=0o700)
    runtime.mkdir(mode=0o700)
    os.chown(portal, 0, 0)
    os.chown(p2s, ubuntu.pw_uid, ubuntu.pw_gid)
    os.chown(runtime, ubuntu.pw_uid, ubuntu.pw_gid)
    for name in sorted(expected_portal):
        install_file(portal_source / name, portal / name, 0, 0)
    for name in sorted(expected_p2s):
        install_file(p2s_source / name, p2s / name, ubuntu.pw_uid, ubuntu.pw_gid)
    print(json.dumps({
        "installed": True,
        "portal_owner": "root:root",
        "p2s_owner": "ubuntu:ubuntu",
        "identity_parent_mode": "0711-no-listing",
        "custody_directory_mode": "0700",
        "file_mode": "0600",
        "separate_runtime_directory": True,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
