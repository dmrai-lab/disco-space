"""Read the ZeroGPU lock and check installed distributions before loading the page."""

import json
import sys
import re
from importlib import metadata
from urllib.parse import urlsplit


ZERO_LOCK = "requirements-zero.lock"
PIN = re.compile(r"([a-zA-Z0-9][a-zA-Z0-9_.-]*)==([a-zA-Z0-9][a-zA-Z0-9.!+_-]*)")
SHA256 = re.compile(r"--hash=sha256:([a-f0-9]{64})")


# Packages the Space builder installs itself, with a version of its own choosing, in the same pip command as our staged
# requirements: gradio at the README's ``sdk_version`` and spaces at whatever the builder ships. Their versions are not
# ours to pin, so the deploy does not stage them and the startup check does not compare them with the lock; it only
# requires them to be importable and reports what the builder gave. The lock still holds them (the CI stack installs it
# verbatim), and a test holds its gradio to the README's ``sdk_version``.
BUILDER_OWNED = frozenset({"spaces", "gradio"})


def canonical_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def is_builder_owned(name):
    return canonical_name(name) in BUILDER_OWNED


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
        canonical = canonical_name(name)
        if canonical in seen:
            raise SystemExit(f"zero_lock_invalid: {path.name}: duplicate {name}")
        seen.add(canonical)
        pins.append((name, version, tuple(digest[1] for digest in hashes)))
    if not pins:
        raise SystemExit(f"zero_lock_invalid: {path.name}: empty")
    return pins


def wheel_sha256(origin):
    """Extract the archive digest from pip's origin data for a wheel."""
    try:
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
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return None


def installed_wheel_sha256(dist):
    """Read the installer-recorded archive digest for a direct wheel install."""
    # RECORD hashes extracted files. Index installs by name omit direct_url.json.
    try:
        return wheel_sha256(json.loads(dist.read_text("direct_url.json") or "{}"))
    except (OSError, ValueError):
        return None


def report_wheel_hashes(path):
    """Read wheel provenance from the pip invocation that installed the staged pins."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["version"] != "1":
            raise ValueError(f"unsupported report version {report['version']!r}")
        wheels = {}
        for item in report["install"]:
            metadata = item["metadata"]
            key = canonical_name(metadata["name"]), metadata["version"]
            if key in wheels:
                raise ValueError(f"duplicate distribution {metadata['name']}")
            wheels[key] = wheel_sha256(item["download_info"])
    except (OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"zero_install_report_invalid: {path.name}: {exc}") from None
    return wheels


def check_zero_lock(path, *, install_report=None):
    """Refuse startup when any locked pin lacks matching install evidence. Builder-owned packages must be installed but
    are not compared with the lock; returns {name: installed version} of those, for the page to state."""
    report_hashes = report_wheel_hashes(install_report) if install_report is not None else None
    builder_versions = {}
    version_only = []     # pins whose install recorded no wheel hash: an index install by name (the Space builder's) writes none
    for name, version, hashes in read_lock(path):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            raise SystemExit(f"zero_lock_mismatch: {name} installed missing, locked {version}") from None
        if is_builder_owned(name):
            builder_versions[canonical_name(name)] = dist.version
            continue
        if dist.version != version:
            raise SystemExit(f"zero_lock_mismatch: {name} installed {dist.version}, locked {version}")
        if report_hashes is None:
            digest = installed_wheel_sha256(dist)
        else:
            digest = report_hashes.get((canonical_name(name), version))
        if digest is None and report_hashes is None:
            version_only.append(name)     # the version matched; no hash exists to compare (a wrong hash is still refused)
            continue
        if digest not in hashes:
            expected = ", ".join(hashes)
            installed = digest if digest is not None else "wheel archive SHA-256 unavailable"
            raise SystemExit(f"zero_lock_mismatch: {name} installed {version} / {installed}, "
                             f"locked {version} / {expected}")
    if version_only:
        print(f"zero_lock: {len(version_only)} pins checked by version only: the builder's index install records no "
              "wheel archive SHA-256 (a recorded hash is still compared, and an install report's missing hash refused)",
              file=sys.stderr, flush=True)
    return builder_versions
