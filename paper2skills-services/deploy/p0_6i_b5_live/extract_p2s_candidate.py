#!/usr/bin/env python3
"""Verify and safely extract the immutable B4 package used by B5."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat
import tarfile


PACKAGE = Path("/opt/paper2skills/releases/p0-6i-b5-20260814T102750Z/packages/p2s-service-p0-6i-b4-20260814.tar.gz")
OUTPUT = Path("/opt/paper2skills/releases/p0-6i-b5-20260814T102750Z/runtime/p2s-candidate")
EXPECTED_PACKAGE_SHA = "fd2099e18286a2cf36485b0a9ee73102c39bab82204b371c2e97bcbd81dc18cb"
EXPECTED = {
    "app.py": "226e241f42dce9454a1ac3bf007c6f8dde019b600b4a7bf471e382df238f057e",
    "capabilities.json": "27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068",
    "feishu_oauth.py": "815667a4db869fd0072c1d4468018f899e2ccbfc013a6eb2b8696442c6cf4c56",
    "p0-6i-b4-identity.conf": "5f812ae51161a1fb9c292176d21292622230a5fb2b517e8f08ae92c0fd88b96f",
    "portal_identity.py": "f63bc6a12ff25a163d4d20b6462ceebe37bfb0641e3d53dde6ce229a188e2601",
    "portal_identity_http.py": "4e8ae308b73dfc6f269efb71cbccf3c9149bb66828a6987afa78339367e7e798",
    "portal_identity_issuer.py": "3fa75bef02c5f2a97a97e372a7fbbfc46128a8c106b690f7805ea844c6048bac",
    "portal_identity_v2.py": "d85cea34aaf8b852477dfe0fedc330e53b5cdb65de4b8a3687c43bbf254d60fa",
    "requirements.txt": "e1f4ec919e40f164e1db5f3e658ba2f6a3104d1a8703adb0524dee25e5431b05",
}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> int:
    if digest(PACKAGE.read_bytes()) != EXPECTED_PACKAGE_SHA:
        raise SystemExit("package_sha256_mismatch")
    if OUTPUT.exists() or OUTPUT.is_symlink():
        raise SystemExit("candidate_output_already_exists")
    OUTPUT.mkdir(parents=True, mode=0o700)
    with tarfile.open(PACKAGE, "r:gz") as archive:
        members = archive.getmembers()
        if {member.name for member in members} != set(EXPECTED):
            raise SystemExit("package_member_set_mismatch")
        for member in members:
            if not member.isfile() or member.name.startswith("/") or ".." in Path(member.name).parts:
                raise SystemExit("unsafe_package_member")
            source = archive.extractfile(member)
            if source is None:
                raise SystemExit("package_member_unreadable")
            raw = source.read()
            if digest(raw) != EXPECTED[member.name]:
                raise SystemExit(f"package_member_sha256_mismatch:{member.name}")
            target = OUTPUT / member.name
            target.write_bytes(raw)
            target.chmod(0o600)
    OUTPUT.chmod(0o700)
    print(json.dumps({"verified": True, "member_count": len(EXPECTED), "package_sha256": EXPECTED_PACKAGE_SHA}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
