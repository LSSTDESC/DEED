# DEED container image, for NERSC Spin (or anywhere a container runs).
#
# Build and try it on a Perlmutter login node:
#     podman-hpc build -t deed:0.1 .
#     podman-hpc run --rm -p 8050:8050 deed:0.1
# then open http://localhost:8050 through an SSH tunnel.
#
# The image holds the code and its Python environment, not data: the example
# .sacc file in the repo is the only dataset inside it (at /app/). NERSC files
# reach a running container through volume mounts set up on Spin.

### Same Python as the development venv (.venv, 3.13.11)
FROM python:3.13.11-slim

WORKDIR /app

### Dependencies first, in their own layer, so a code-only change rebuilds in
### seconds. lsstdesc-dataregistry must go in with --no-deps (see
### requirements-dataregistry.txt).
COPY requirements.txt requirements-dataregistry.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir --no-deps -r requirements-dataregistry.txt

COPY . .

### The repo's files are group-only (rw-rw----) on NERSC, and COPY keeps those
### modes. Spin runs the container as a non-root NERSC user, who couldn't read
### them, so open them up to everyone (read, plus execute on directories).
RUN chmod -R a+rX /app

### That user has no writable home in the image; matplotlib (behind getdist)
### and other libraries write config and caches there
ENV HOME=/tmp \
    MPLCONFIGDIR=/tmp \
    PYTHONUNBUFFERED=1

EXPOSE 8050

### gunicorn serves the Flask object app.py exposes as `server`. Two worker
### processes, not threads: matplotlib isn't thread-safe. The timeout is long
### because a first chain plot or registry lookup can take several seconds.
### Datasets aren't preloaded (main() doesn't run under gunicorn); add them in
### the sidebar.
CMD ["gunicorn", "app:server", "--bind", "0.0.0.0:8050", "--workers", "2", "--timeout", "120", "--access-logfile", "-"]
