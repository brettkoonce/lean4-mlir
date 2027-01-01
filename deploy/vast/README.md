# The bench box as a vast.ai image

An image that boots on a rented multi-card CUDA instance and measures it, with no setup on the
instance: Ubuntu 24.04 plus this tree built (the pinned CUDA 12.9 venv, the PJRT shim, the
Lean toolchain, Mathlib's cache, the verified ImageNet trainers, the JAX trainers). The instance's
on-start command runs [`onstart.sh`](onstart.sh), which starts [`bench.sh`](bench.sh) once. The
image is amd64 and needs only a host driver new enough for CUDA 12.9; it carries no CUDA of its own
outside the venv's wheels.

| file | what it is |
|---|---|
| `Dockerfile`, `Dockerfile.dockerignore` | the image; built from the repo root |
| `build.sh` | `docker build` with the revision as the tag; pushes nothing |
| `bench.sh` | the boot run: box facts, JAX on every card, shim smoke, bare-card rows, fed rows if ImageNet is there |
| `onstart.sh` | the on-start command: `bench.sh` in the background, to `/var/log/lean4-mlir-bench.log` |
| [`../tour.sh`](../tour.sh) | the book's three small tiers (MNIST, CIFAR-10, Imagenette) on one card, timed and costed; their trainers are built into the image |

## The tour on a rented card

The image also carries the thirteen trainers of the README's tour, so on any single-card CUDA
instance started from it the book's small tiers are one command:

    cd /opt/lean4-mlir && PRICE=<dollars an hour> deploy/tour.sh

It fetches the three datasets, runs `lake run mnist`, `cifar` and `imagenette`, and prints each
tier's wall clock, every net's last-epoch accuracy, the total and the cost. `deploy/tour.sh mnist
cifar` runs only those tiers. Nothing here needs ImageNet, many cores or much host RAM.

## 1. Build and push (any box with docker and ~70 GB free; no GPU needed)

    git clone https://github.com/brettkoonce/lean4-mlir.git && cd lean4-mlir
    git checkout bench/a100-probe
    gh auth token | docker login ghcr.io -u <github user> --password-stdin   # token needs write:packages
    IMAGE=ghcr.io/<github user>/lean4-mlir deploy/vast/build.sh
    docker push ghcr.io/<github user>/lean4-mlir:<rev>                       # build.sh prints this line

The package is public on ghcr.io, so an instance pulls it with no credentials and no transfer
charge.

The Lean build is the long step (Mathlib's cache downloads; the trainers and their renders
compile). A source edit rebuilds from `COPY . .` down; the venv
layer is keyed on `jax/requirements-cuda-lock.txt` alone.

Try it before pushing, on a box with NVIDIA cards and the container toolkit:

    docker run --rm --gpus all --entrypoint bash ghcr.io/<github user>/lean4-mlir:<rev> \
      -c 'BENCH_OUT=/tmp/bench bash /opt/lean4-mlir/deploy/vast/bench.sh'

## 2. Rent

A vast.ai template with:

- **Image** `ghcr.io/<github user>/lean4-mlir:<rev>`
- **Launch mode** SSH
- **On-start** `bash /opt/lean4-mlir/deploy/vast/onstart.sh`
- **Disk** 80 GB without ImageNet, 250 GB with it
- **Environment**, all optional:

| variable | default | |
|---|---|---|
| `BENCH_PRICE` | – | the instance's $/hr; adds a cost column to the summary |
| `BENCH_NETS` | `a1 vitb cnxs cnxb a2 vits` | the bare-card rows, in order |
| `BENCH_FED_NETS` | `a1 vitb cnxs cnxb` | the fed rows |
| `BENCH_IMAGES` | `150000` | images per fed row |
| `BENCH_AUTORUN` | `1` | `0` boots without running |
| `TFDS_DATA_DIR` | `/workspace/tensorflow_datasets` | where `imagenet2012/` is looked for |

The rows are the four-card jobs' own renders, so the instance wants four cards of 16 GB or more
(fewer get no device rows).

## 3. Read it

`/var/log/lean4-mlir-bench.log` follows the run and ends on

    ════ BENCH DONE … — results in /workspace/lean4-mlir-bench/<date>-<host>/

with `summary.txt` (step time, peak memory per card, and the hours a verified pass takes at that
step), `device-<net>.txt`, `box.txt` and `bench.log` beside it. Copy that directory off, then
**destroy the instance: nothing here stops the rental.** By hand, or again:

    BENCH_FORCE=1 bash /opt/lean4-mlir/deploy/vast/bench.sh

## 4. With ImageNet

Without `imagenet2012` under `$TFDS_DATA_DIR` the run stops after the bare-card rows. With it,
the tree is read once into page cache, the loader is measured alone at 8-64 workers, and
`lake run bench` runs each fed net on both paths. The tree is the tfds one the trainers read,
144 GB:

    rsync -a --info=progress2 ~/tensorflow_datasets/imagenet2012 <host>:tensorflow_datasets/

⚠ The job confs' `SHIM_WORKERS` (4 or 8) are ares's; on cards several times faster the fed rows
will read loader-bound until those are raised. The loader sweep above is what says to what.

## 5. Training on the instance

The image is the whole tree with the eight ImageNet trainers built, so a run is the command it is
on any box. With `imagenet2012` under `$TFDS_DATA_DIR` (§4), over SSH:

    cd /opt/lean4-mlir
    lake run imagenet                 # every row's plan; runs nothing
    lake run imagenet start a2        # one row, supervised: resumes from its checkpoint

Logs go to `runs/<date>-<job>/` and the checkpoint to `.lake/build/`, one file per render, written
every epoch; a relaunch after an interruption resumes from it. The tree in the image is not a git
checkout, and `supervise.sh` rebuilds the trainer from source at every launch, so a source edit on
the instance takes effect at the next launch. Copy `runs/` and the checkpoint off before destroying
the instance.
