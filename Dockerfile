# The DiSCo Space image: python 3.11, the hash-locked stack (requirements.lock, from requirements.txt), the app on port 7860.
# Built by Hugging Face on every push to the Space repo (no GPU at build time: JAX compiles at first use, into
# JAX_COMPILATION_CACHE_DIR, which lives on the Space's persistent storage when one is mounted at /data; the layout
# dmipy-replay downloads from the Hub goes to DMIPY_REPLAY_CACHE beside it).
FROM python:3.11-slim

RUN useradd -m -u 1000 user
ENV PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_FLAGS=--xla_gpu_deterministic_ops=true \
    JAX_COMPILATION_CACHE_DIR=/data/jax-cache \
    JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.5 \
    HF_HOME=/data/hf \
    DMIPY_REPLAY_CACHE=/data/replay \
    MPLCONFIGDIR=/tmp/mpl

WORKDIR /app
# pip is pinned (no self-upgrade to whatever is newest); requirements.lock: requirements.txt resolved and hash-locked (tools/lock.sh); pip refuses any file whose sha256 is not in it
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir pip==26.3.1 && pip install --no-cache-dir --require-hashes --no-deps -r /app/requirements.lock

# the CUDA wheels' libraries, or the plugin falls back to the CPU silently
RUN python - <<'EOF'
import glob, os, site
libs = sorted(set(os.path.dirname(p) for sp in site.getsitepackages() for p in glob.glob(os.path.join(sp, "nvidia", "*", "lib"))))
open("/etc/ld.so.conf.d/nvidia-wheels.conf", "w").write("\n".join(libs) + "\n")
EOF
RUN ldconfig

COPY --chown=user space /app/space
COPY --chown=user data /app/data
COPY --chown=user tests /app/tests
COPY --chown=user entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh && mkdir -p /data && chown user /data

USER user
EXPOSE 7860
CMD ["/app/entrypoint.sh"]
