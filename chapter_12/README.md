# Chapter 12 — Deployment of AI Services

`pp. 445–494` · *Building Generative AI Services with FastAPI* · Alireza Parandeh, O'Reilly 2025

Four deployment targets, and a model-serving service rules out two of them immediately. The
rest of the chapter is Docker: layers, storage, networking, and the optimizations that take a
1.42 GB image to 34 MB.

## What the chapter argues

| target | what you get | what stops you |
| ------ | ------------ | -------------- |
| **VM** | full access to the guest OS, hardware, and **GPU drivers**; SSH in to debug | you own patching, updates, networking; runs 24/7 whether used or not; scales badly |
| **Serverless** | pay per invocation, generous free tiers, scales itself | small resource allocation and a **10-minute timeout** |
| **Managed app platform** | fastest path to a URL — TLS, domains, load balancing, monitoring included | PaaS pricing; runtime and version support is not guaranteed; **CPU only** |
| **Containers** | runs identically anywhere, boots in under a second, scales horizontally | you still need somewhere to run it |

The two exclusions matter more than the four options:

- **Serverless cannot self-host a model.** Ten minutes is not enough, and the allocation is too
  small. Use it only when the model lives behind a provider's API, so the function is doing I/O.
- **Managed platforms have no GPU.** CPU, memory, and disk only. GPU work needs a VM,
  on-premises hardware, or a dedicated AI platform — Azure ML, Vertex AI, Bedrock, SageMaker,
  Hugging Face Inference Endpoints, Replicate.

Containers are the answer that composes with all three: build once, run on a VM, a managed
platform that accepts images, or a Kubernetes cluster.

## Virtualization against containerization

A **VM** virtualizes hardware. A hypervisor allocates CPU, memory, and storage from the host,
and each VM runs a full guest OS on top.

A **container** virtualizes the OS kernel. Containers share the host kernel and package only the
application and its dependencies, which is why they measure in megabytes and start in under a
second, while a VM measures in gigabytes and boots an operating system.

One sentence to keep: **virtualization abstracts hardware; containerization abstracts the
kernel.**

Docker's numbers at print: about 22% of the virtualization platform market, 9 million
developers, 11 billion image downloads a month.

## Docker architecture

- **Client** — the `docker` CLI and Docker Desktop, talking to the server over a REST API.
- **Server** — the `dockerd` daemon, which owns image and container lifecycles.
- **Image** — an immutable package, the recipe. **A container is a running instance of one.**

Images are immutable and additive. You can layer onto one; you cannot remove from it. Changing
anything means building a new image.

## The Dockerfile

```dockerfile
# Example 12-5
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim AS base

WORKDIR /code
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade -r requirements.txt
COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Two details that trip people up:

- **`EXPOSE` publishes nothing.** It documents the port for the daemon and for readers. Access
  requires `-p` at run time.
- **`--host 0.0.0.0`, not `127.0.0.1`.** Bound to loopback, the server is unreachable from
  outside the container no matter how the ports are mapped.

Watch the handler name in the chapter's sample app: a route function called `generate_text` that
calls the imported `generate_text` shadows the import and recurses into itself. Name the
controller `serve_text_controller` and the collision disappears.

## Registries

```bash
docker build -t genai-service:latest .
docker image tag genai-service:latest docker.io/myrepo/genai-service:latest
docker login
docker image push docker.io/myrepo/genai-service:latest
```

`<name>:<tag>`, defaulting to `latest` — which is exactly why `latest` is dangerous: the next
push to the same tag silently replaces what is there. Tag with a version.

Registries are also what makes orchestration possible: Kubernetes pulls from one to run N
instances. Docker Hub is public by default; ACR, ECR, and Google Artifact Registry are the
private options.

**An image built on one architecture only runs on that architecture.** Building on an Apple
Silicon Mac and deploying to an x86 host needs `buildx` and an explicit platform.

## Layers and the union filesystem

Docker merges directories from separate filesystems into one coherent view using **Unionfs**.
The reason is arithmetic: ten containers from a 1 GB image would need 10 GB if each copied the
files, and copying 1 GB per start would ruin cold-start time. Unionfs mounts shared read-only
layers instead, so the ten containers share one copy and add only a thin writable layer each.

Which instructions create layers matters for image size:

| creates a layer | metadata only, no layer |
| --------------- | ----------------------- |
| `RUN`, `COPY`, `ADD`, `ENV` | `WORKDIR`, `CMD`, `ENTRYPOINT`, `LABEL` |

Each layer is cached and reused on rebuild if its instruction and inputs are unchanged. The
container's final writable layer is ephemeral and dies with the container.

## Storage

**Everything written inside a container is lost when it stops.** Logs, generated files,
databases — all of it, unless it goes somewhere else.

| mount | where it lives | for |
| ----- | -------------- | --- |
| **Volume** | managed by Docker, on the host but outside its directory tree | the default. I/O-optimised, shareable between containers |
| **Bind mount** | a host path mapped into the container | local development, where you want to edit files from both sides |
| **tmpfs** | host RAM, never written to disk | caches, secrets, model scratch. Linux only, not shareable |

```bash
docker volume create data
docker run -v "$(pwd)/src":/app genai-service      # bind mount — absolute path required
docker run --tmpfs /cache genai-service
```

**`-v src:/app` is not a bind mount.** Without a leading `/` or `./`, Docker reads `src` as the
name of a *volume* and quietly creates an empty one. The bug looks like your code vanished.

`COPY` and a bind mount are opposites and worth keeping straight: `COPY` takes a snapshot at
build time; a bind mount gives the container live access to the host directory. Which means a
container can delete your source files for real.

tmpfs also sidesteps a performance cost: the writable layer goes through the storage driver, so
writes to it are slower than writes to a volume or to memory.

## Permissions

Containers run as **root** by default, so files a container creates in a bind mount are owned by
root on the host, and your normal user account cannot edit them. Worse, a compromised container
running as root is a compromised host.

```dockerfile
# Example 12-6, corrected — Debian/Ubuntu bases
ARG USERNAME=fastapi
ARG USER_UID=1001
ARG USER_GID=1001

RUN groupadd --gid $USER_GID $USERNAME \
    && adduser --disabled-password --gecos "" \
       --shell "/sbin/nologin" \
       --home "/nonexistent" --no-create-home \
       --uid "${USER_UID}" --gid "${USER_GID}" \
       $USERNAME

USER $USERNAME
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

`--uid "${USER_UID}"` — referencing an undefined `${UID}` there makes the build fail or, worse,
create a user with the wrong id. And `USER` goes **last**: installs need root, so switch once at
the end rather than toggling back and forth and adding layers.

At run time: `docker run --user "$(id -u):$(id -g)" genai-service`. The flag needs a value.

Reading `ls -l`, since this is where the time goes:

```
drwxr-xr-x  2 root root  4096 Oct 1 10:00 myscripts
│└┬┘└┬┘└┬┘
│ │  │  └── others:  r-x
│ │  └───── group:   r-x
│ └──────── owner:   rwx
└────────── d = directory
```

| octal | symbol | | octal | symbol |
| ----- | ------ | - | ----- | ------ |
| 7 | `rwx` | | 3 | `-wx` |
| 6 | `rw-` | | 2 | `-w-` |
| 5 | `r-x` | | 1 | `--x` |
| 4 | `r--` | | 0 | `---` |

`chown -R user:group dir` changes ownership; `chmod -R 755 dir` changes permissions. And the
warning that ends the section: **bind mounts replace container permissions with the host's**, so
a carefully configured `chmod` inside the image is overwritten the moment you mount over it.

## Networking

Containers get a bridge network by default, which lets them make outbound connections but
publishes nothing inward.

| driver | does | for |
| ------ | ---- | --- |
| **Bridge** (default) | connects containers on one host; user-defined ones get embedded DNS | almost everything |
| **Host** | no isolation — container shares the host's network namespace | performance, or a container needing many ports. Linux only |
| **None** | loopback only | isolation, network debugging, simulating outages |
| Overlay | across hosts, or a Swarm cluster | multi-host |
| Macvlan | MAC addresses as if physically attached | legacy systems watching network traffic |
| IPVlan | full control of IPv4/IPv6 addressing | advanced topologies |

**Use a user-defined bridge network, not the default one.** Two reasons, and the second is the
one that changes how you write code:

```bash
docker network create genai-net
docker run --network genai-net --name db postgres
docker run --network genai-net --name genai-service genai-service
```

- **Isolation.** Everything on the default bridge can reach everything else on it, including
  services with no business talking to each other.
- **DNS by name.** On a user-defined network, containers resolve each other by container name.
  The app connects to `db:5432`, not to an IP address that changes on every restart.

That embedded DNS is invisible from the host, so reaching the database from your laptop still
needs `-p 5432:5432` and `localhost`.

Two facts worth knowing before they bite:

- **Docker rewrites firewall rules.** `-p 8000:8000` will open port 8000 to the outside even if
  you closed it on the host. Bind it explicitly with `-p 127.0.0.1:8000:8000` when you only
  want local access.
- **A single Linux bridge network tops out around 1,000 containers**, a kernel limit. Past it,
  inter-container communication breaks.

**GPUs**: `--gpus=all`, with the CUDA toolkit and drivers on the host. Then PyTorch and
`transformers` find the device by themselves — `device_map="cuda"` on the pipeline, plus
`accelerate` installed.

## Docker Compose

One YAML for every container, network, volume, and secret:

```yaml
# Example 12-9, trimmed
services:
  server:
    build: .
    ports: ["8000:8000"]
    environment:
      ALLOWED_CORS_ORIGINS: $ALLOWED_CORS_ORIGINS
    secrets: [openai_api_token]
    volumes: ["./src/app:/code/app"]
    networks: [genai-net]

  db:
    image: postgres:12.2-alpine
    ports: ["5433:5432"]
    volumes: ["db-data:/var/lib/postgresql/data"]
    networks: [genai-net]

volumes:
  db-data:
networks:
  genai-net:
    driver: bridge
secrets:
  openai_api_token:
    environment: OPENAI_API_KEY
```

`docker compose up` / `down` / `logs` / `ps`. `secrets:` is how API keys reach the container
without sitting in the shell environment where any process can read them.

**`docker compose watch`** beats a bind mount for development, because it can ignore paths:

```yaml
services:
  server:
    develop:
      watch:
        - action: sync
          path: ./src
          target: /code
```

**Override files** separate the environments: `compose.yml` holds production, `compose.override.yml`
adds `--reload`, local volumes, and a development database, and `docker compose up` merges them
automatically.

GPU access in Compose:

```yaml
services:
  app:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

## Optimizing images

The chapter's headline table, and it is the argument for the whole section:

| step | build time | image size |
| ---- | ---------- | ---------- |
| initial | 352.9 s | 1.42 GB |
| minimal base image | 38.5 s | 1.38 GB |
| caching | 24.4 s | 1.38 GB |
| layer ordering | 17.9 s | 1.38 GB |
| **multi-stage build** | **10.3 s** | **0.034 GB** |

34× faster, 42× smaller.

**1. Minimal base image.**

| image | size |
| ----- | ---- |
| `alpine:3.20` | 12.1 MB |
| `python:3.12-alpine` | 71.4 MB |
| `python:3.12-slim` | 186 MB |

The rule: **slim if you care about build time, Alpine if you care about image size.** Alpine uses
musl instead of glibc, so many Python wheels do not exist for it and get compiled from source —
which is why a smaller base can mean a slower build. For an ML image, slim is usually right.

**2. Avoid the GPU runtime if you can.** GPU inference through `transformers` costs **3 GB of
NVIDIA packages plus 1.6 GB of torch** before your code. There is no trimming that. But if CPU
inference is acceptable, exporting to **ONNX** with INT8 quantization takes a **5–10 GB image
down to about 0.5 GB**:

```bash
pip install "transformers[onnx]"
python -m transformers.onnx --model=distilbert/distilbert-base-uncased onnx/
```

```python
# Example 12-13
session = InferenceSession("onnx/model.onnx")
inputs = tokenizer("Using DistilBERT with ONNX Runtime!", return_tensors="np")   # numpy, not pt
output = session.run(output_names=["last_hidden_state"], input_feed=dict(inputs))
```

This is chapter 10's quantization showing up as a deployment cost, which is the connection the
book does not quite draw.

**3. Externalize the model.** Baking weights into the image inflates both build time and size.
Download at startup from object storage, or mount a persistent volume. The caveat is real: if
the download is slow, **health checks fail and the platform kills the container before it is
ready.** Lengthen the startup probe, or bake the model in as a last resort.

**4. Layer ordering.** A changed layer invalidates every layer after it, so order from stable to
volatile:

```dockerfile
# wrong — any source edit reinstalls every dependency
COPY . .
RUN pip install -r requirements.txt

# right — dependencies only reinstall when requirements.txt changes
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
```

Related: combine `RUN` commands with `&&` to avoid extra layers, and specifically
`apt-get update && apt-get install -y ...` in one instruction, so a cached `update` layer cannot
leave `install` pulling stale package indexes.

**5. Keep the build context small.** Everything in the context goes to the builder, and a change
to any of it can invalidate the cache. A `.dockerignore` next to the Dockerfile:

```
**/.DS_Store
**/__pycache__
**/.mypy_cache
**/.ruff_cache
**/.venv
**/.env
**/.git
```

The `.env` line is not optional — without it, `COPY . .` bakes your API keys into an image
layer, where they stay even if a later layer deletes the file.

**6. Cache and bind mounts in `RUN`.** A cache mount persists across builds without becoming a
layer:

```dockerfile
RUN --mount=type=cache,target=/root/.cache/huggingface \
    pip install transformers && \
    python -c "from transformers import AutoModel; AutoModel.from_pretrained('bert-base-uncased')"
```

No `&&` between the mount flag and the command — the flag is part of the `RUN` instruction, not
a shell statement.

For CI, an external cache: `docker buildx build --cache-from type=registry,ref=user/app:buildcache .`

**7. Multi-stage builds**, the one that produced the 42× reduction. Build in one stage, copy only
the artifacts into the next, and leave the compilers behind:

```dockerfile
# Stage 1: base — heavy work, cached
FROM python:3.12-slim AS base
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"          # activate it, or pip installs to the system Python
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=requirements.txt,target=requirements.txt \
    pip install -r requirements.txt

# Stage 2: production — artifacts only
FROM python:3.12-slim AS production
COPY --from=base /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /code
COPY . .
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

# Stage 3: development — production plus tooling
FROM production AS development
COPY ./requirements_dev.txt ./
RUN pip install --no-cache-dir -r requirements_dev.txt
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
```

Two things the chapter's version gets wrong and are easy to repeat. **A venv that is never on
`PATH` does nothing** — `python -m venv /opt/venv` followed by a bare `pip install` installs to
the system interpreter, and copying `/opt/venv` to the next stage copies an empty directory. And
a stage that is `FROM production` already **has** everything from production, so
`COPY --from=production /opt/venv /opt/venv` is a no-op.

Build a specific stage with `docker build --target development .`

## `docker init`

```bash
docker init      # generates .dockerignore, compose.yaml, Dockerfile, README.Docker.md
```

Worth running on an existing project: what it generates already follows the practices above —
`.dockerignore`, ordered layers, bind and cache mounts for installs, and a non-root user.

## For this repo

No `examples/` yet. Build order:

1. **`docker init`** as the starting point, then edit rather than writing from scratch.
2. **`.dockerignore`** with `.venv`, `.env`, `.git`, `__pycache__`, `.mypy_cache`, `.ruff_cache`
   — all of which exist here already and none of which belong in an image.
3. **A `uv`-based Dockerfile.** This project uses `uv` and a `uv.lock`, not `requirements.txt`,
   so copy `pyproject.toml` and `uv.lock` first, run `uv sync --frozen --no-dev`, then copy the
   source. Same layer ordering, better caching, because the lockfile changes far less often than
   the code.
4. **A multi-stage build**: `base` for the sync, `production` without the dev group,
   `development` adding it back with `--reload`.
5. **`compose.yaml`** with the FastAPI service, Postgres (chapter 7), Qdrant (chapter 5), and
   Redis (chapters 9 and 10) on one user-defined `genai-net`, so the app reaches them as `db`,
   `qdrant`, and `redis` rather than by IP.
6. **`compose.override.yml`** for local development, with `watch` on the source directory.
7. **Non-root user** in the final stage, and `.env` through Compose `secrets` rather than
   `environment`.

Decision: **models stay out of the image.** Weights download at startup from the Hugging Face
cache mounted as a volume, so the image stays small and the model can change without a rebuild.
If startup probes complain, lengthen them before considering baking anything in.

The models here are small enough for CPU, so no GPU runtime and its 4.6 GB, and ONNX with INT8
is the path if the image still needs to shrink.

---

*Study notes from* **Building Generative AI Services with FastAPI** *by Alireza Parandeh
(O'Reilly, 2025) — summarised for personal reference, with short cited excerpts. All ideas and
examples are the author's; see [Attribution](../README.md#attribution). Buy the book:
<https://buildinggenai.com>*
