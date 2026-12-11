"""Compare the current allocation with this run's earlier phases."""
import hmac
import json
import os
from pathlib import Path
import secrets


def verify_allocation(directory, devices, *, existing_evidence):
    """Persist a private, per-run keyed digest. Device identifiers remain in memory."""
    record = Path(directory) / ".allocation-check"
    members = json.dumps(devices, separators=(",", ":")).encode()
    if record.exists():
        saved = json.loads(record.read_text())
        key = bytes.fromhex(saved["key"])
        current = hmac.digest(key, members, "sha256").hex()
        if not hmac.compare_digest(current, saved["digest"]):
            raise ValueError("The visible GPU allocation changed within a run")
        return
    if existing_evidence:
        raise ValueError("The existing run is missing its private allocation check")
    key = secrets.token_bytes(32)
    value = dict(key=key.hex(), digest=hmac.digest(key, members, "sha256").hex())
    # The caller holds the run lock throughout this operation.
    fd = os.open(record, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(value, f)
