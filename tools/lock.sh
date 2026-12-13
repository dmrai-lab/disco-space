#!/bin/bash
# The hash-locked stack of the Space: requirements.txt (the human-readable input) resolved with uv into
# requirements.lock, every distribution with its sha256, for the Space's own Python (3.11) and platform (linux x86_64,
# glibc >= 2.28). The images install from the lock with `pip install --require-hashes`.
#
#     tools/lock.sh           re-resolve (the pins already in requirements.lock are kept where requirements.txt still
#                             allows them, so only an edited requirement moves a version) and write requirements.lock
#     tools/lock.sh --check   re-resolve into a scratch file and fail when it differs from requirements.lock: the lock
#                             is not current with requirements.txt (someone edited the input without re-locking)
#     tools/lock.sh --upgrade re-resolve every package to the newest version the input allows
#
# Needs uv (https://docs.astral.sh/uv/), $UV to name it if it is not `uv` on the PATH. The lock tool's version is
# recorded in the lock's header.
set -euo pipefail
cd "$(dirname "$0")/.."
UV="${UV:-uv}"
LOCK=requirements.lock
resolve() {   # resolve() OUT [extra uv flags]
  local out="$1"; shift
  "$UV" pip compile requirements.txt --generate-hashes --python-version 3.11 --python-platform x86_64-manylinux_2_28 \
    --no-annotate --custom-compile-command "tools/lock.sh" -o "$out" "$@"
}
case "${1:-}" in
  "")        resolve "$LOCK" ;;
  --upgrade) resolve "$LOCK" --upgrade ;;
  --check)
    scratch="$(mktemp -d "${TMPDIR:-/tmp}/lock-check.XXXXXX")"
    cp "$LOCK" "$scratch/requirements.lock"           # the existing pins are preferred, so a current lock re-resolves to itself
    resolve "$scratch/requirements.lock" >/dev/null 2>"$scratch/err" || { cat "$scratch/err"; echo "requirements.txt cannot be resolved against the lock: run tools/lock.sh" >&2; exit 1; }
    if ! diff -u "$LOCK" "$scratch/requirements.lock"; then
      echo "requirements.lock is not current with requirements.txt: run tools/lock.sh and commit the result" >&2
      exit 1
    fi
    echo "requirements.lock is current with requirements.txt" ;;
  *) echo "usage: tools/lock.sh [--check|--upgrade]" >&2; exit 2 ;;
esac
