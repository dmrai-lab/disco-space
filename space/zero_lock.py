"""Read the ZeroGPU lock and check installed distributions before loading the page."""

import json
import re
from importlib import metadata
from urllib.parse import urlsplit


ZERO_LOCK = "requirements-zero.lock"
PIN = re.compile(r"([a-zA-Z0-9][a-zA-Z0-9_.-]*)==([a-zA-Z0-9][a-zA-Z0-9.!+_-]*)")
SHA256 = re.compile(r"--hash=sha256:([a-f0-9]{64})")


def read_lock(path):
    """Return (name, version, archive hashes) in lock order."""
    pins = []
    seen = set()
    for line in path.read_text(encoding="utf-8").replace("\\\n", "").splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        pin, *options = fields
        match = PIN.fullmatch(pin)
        hashes = [SHA256.fullmatch(option) for option in options]
        if match is None or not hashes or not all(hashes):
            raise SystemExit(f"zero_lock_invalid: {path.name}: {pin}")
        name, version = match.groups()
        canonical = re.sub(r"[-_.]+", "-", name).lower()
        if canonical in seen:
            raise SystemExit(f"zero_lock_invalid: {path.name}: duplicate {name}")
        seen.add(canonical)
        pins.append((name, version, tuple(digest[1] for digest in hashes)))
    if not pins:
        raise SystemExit(f"zero_lock_invalid: {path.name}: empty")
    return pins


def installed_wheel_sha256(dist):
    """Read the installer-recorded archive digest for a direct wheel install."""
    # RECORD hashes extracted files. PEP 610 records the archive itself, but
    # index installs by name do not write direct_url.json.
    try:
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
        url = origin["url"]
        if isinstance(url, str) and urlsplit(url).path.endswith(".whl"):
            archive = origin["archive_info"]
            if "hashes" in archive:
                digest = archive["hashes"]["sha256"]
            else:
                algorithm, _, digest = archive["hash"].partition("=")
                if algorithm != "sha256":
                    return None
            if re.fullmatch(r"[a-f0-9]{64}", digest):
                return digest
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        pass
    return None


def check_zero_lock(path):
    """Refuse startup when any locked pin lacks matching install evidence."""
    for name, version, hashes in read_lock(path):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            raise SystemExit(f"zero_lock_mismatch: {name} installed missing, locked {version}") from None
        if dist.version != version:
            raise SystemExit(f"zero_lock_mismatch: {name} installed {dist.version}, locked {version}")
        digest = installed_wheel_sha256(dist)
        if digest not in hashes:
            expected = ", ".join(hashes)
            installed = digest if digest is not None else "wheel archive SHA-256 unavailable"
            raise SystemExit(f"zero_lock_mismatch: {name} installed {version} / {installed}, "
                             f"locked {version} / {expected}")
