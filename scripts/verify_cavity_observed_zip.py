"""Verify the CRC, path inventory, and SHA-256 of a cavity supplement."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

CHECKSUMS = "checksums/SHA256SUMS.txt"


def verify(archive):
    path = Path(archive)
    with zipfile.ZipFile(path) as bundle:
        names = bundle.namelist()
        if len(set(names)) != len(names) or bundle.testzip() is not None:
            raise ValueError("ZIP has corrupt or duplicate members")
        listed = set()
        for line in bundle.read(CHECKSUMS).decode("utf-8").splitlines():
            expected, name = line.split("  ", 1)
            file = PurePosixPath(name)
            if (file.is_absolute() or ".." in file.parts or "\\" in name or name in listed
                    or not re.fullmatch("[0-9a-f]{64}", expected)):
                raise ValueError(f"Invalid member record: {name}")
            with bundle.open(name) as member:
                actual = hashlib.file_digest(member, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Checksum mismatch: {name}")
            listed.add(name)
        if not listed or set(names) != listed | {CHECKSUMS}:
            raise ValueError("Archive inventory differs from the checksum manifest")
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"zip": str(path.resolve()), "sha256": checksum, "bytes": path.stat().st_size,
            "files": len(names), "crc": "PASS", "all_member_checksums": "PASS"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip")
    print(json.dumps(verify(parser.parse_args().zip), indent=2))
