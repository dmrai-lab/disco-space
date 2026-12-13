#!/bin/bash
# The hash-locked stacks of the two Spaces, each input resolved with uv into its own lock, every distribution with its
# sha256, for the Space's own Python and platform (linux x86_64, glibc >= 2.28):
#
#     requirements.txt       -> requirements.lock        the Docker Space (jax[cuda12]), Python 3.11
#     requirements-zero.txt  -> requirements-zero.lock   the ZeroGPU Space (torch), Python 3.10 (the ZeroGPU image's
#                                                        Python; its README python_version is ignored)
#
# The images install from requirements.lock with `pip install --require-hashes`. The ZeroGPU Space installs the file
# its deploy stages as requirements.txt; pip enters hash-checking mode by itself when a requirement line carries a
# --hash, so staging requirements-zero.lock there makes that install hash-checked too.
#
#     tools/lock.sh           re-resolve both (the pins already in a lock are kept where its input still allows them,
#                             so only an edited requirement moves a version) and write the locks
#     tools/lock.sh --check   re-resolve both into scratch files and fail when either differs from its lock: the lock
#                             is not current with its input (someone edited the input without re-locking)
#     tools/lock.sh --upgrade re-resolve every package to the newest version the inputs allow
#
# Needs uv (https://docs.astral.sh/uv/), $UV to name it if it is not `uv` on the PATH. The lock tool's version is
# recorded in each lock's header.
set -euo pipefail
cd "$(dirname "$0")/.."
UV="${UV:-uv}"
INPUTS=(requirements.txt requirements-zero.txt)
pyver() {   # pyver INPUT: the Python the input's Space runs
  case "$1" in requirements-zero.txt) echo 3.10 ;; *) echo 3.11 ;; esac
}
lock_of() { echo "${1%.txt}.lock"; }
resolve() {   # resolve() INPUT OUT [extra uv flags]
  local in="$1" out="$2"; shift 2
  "$UV" pip compile "$in" --generate-hashes --python-version "$(pyver "$in")" --python-platform x86_64-manylinux_2_28 \
    --no-annotate --custom-compile-command "tools/lock.sh" -o "$out" "$@"
}
case "${1:-}" in
  "")        for in in "${INPUTS[@]}"; do resolve "$in" "$(lock_of "$in")"; done ;;
  --upgrade) for in in "${INPUTS[@]}"; do resolve "$in" "$(lock_of "$in")" --upgrade; done ;;
  --check)
    scratch="$(mktemp -d "${TMPDIR:-/tmp}/lock-check.XXXXXX")"
    rc=0
    for in in "${INPUTS[@]}"; do
      lock="$(lock_of "$in")"
      cp "$lock" "$scratch/$lock"                      # the existing pins are preferred, so a current lock re-resolves to itself
      resolve "$in" "$scratch/$lock" >/dev/null 2>"$scratch/err" || { cat "$scratch/err"; echo "$in cannot be resolved against $lock: run tools/lock.sh" >&2; rc=1; continue; }
      if ! diff -u "$lock" "$scratch/$lock"; then
        echo "$lock is not current with $in: run tools/lock.sh and commit the result" >&2
        rc=1
      else
        echo "$lock is current with $in"
      fi
    done
    exit $rc ;;
  *) echo "usage: tools/lock.sh [--check|--upgrade]" >&2; exit 2 ;;
esac
