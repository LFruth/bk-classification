# Serves the Kev decision model (System One API, POST /v1/systemone) next to the
# comparison services. Kev is not on PyPI, so it is built from the jaredpalmer/kev
# repository, pinned to the kev-1.0 release tag. Weights download into the mounted
# HF cache on first start.
FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

# Pin the Kev repository to the Kev 1.0 release
RUN git clone --depth 1 --branch kev-1.0 https://github.com/jaredpalmer/kev.git /kev
WORKDIR /kev
RUN uv sync --extra serve

# Defensive pins: brotli <1.2.1 breaks the HF Hub downloader's BrotliDecoder
# ("TypeError: process() takes no keyword arguments"), jinja2 <3.1.6 breaks
# transformers' apply_chat_template. Relevant when switching to a model
# whose runtime path pulls these in.
RUN uv pip install "brotli>=1.2.1" "jinja2>=3.1.6"

# The model to serve, defined once here; override per run with -e KEV_MODEL=... .
# Changing this default only invalidates the last layers, so a rebuild is fast.
ENV KEV_MODEL=jaredpalmer/kev-9b

EXPOSE 8008
CMD ["sh", "-c", "exec uv run --extra serve python -m kev.serve --host 0.0.0.0 --port 8008 --run \"$KEV_MODEL\""]
