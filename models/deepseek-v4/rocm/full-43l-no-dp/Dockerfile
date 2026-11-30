# syntax=docker/dockerfile:1
# Four-layer Docker Hub dependency image -> experimental full-depth source runtime.
# NOT evidence of 43L multi-node GPU/bitwise acceptance.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
USER root
ARG RLK_SHA
ARG VERL_SHA
ARG GPU_ARCH=gfx950
ARG RECIPE_COMMIT

LABEL org.opencontainers.image.source="https://github.com/RL-Align/recipes" \
      org.opencontainers.image.revision="${RECIPE_COMMIT}" \
      rl-align.scope="full-43l-four-node-dp1-unvalidated"

RUN set -eu; \
    test -r /opt/dsv4/lib/rlk-isolated-kfd.so; \
    for repo in RL-Kernel verl; do \
      if [ "$repo" = RL-Kernel ]; then commit="$RLK_SHA"; else commit="$VERL_SHA"; fi; \
      rm -rf "/opt/dsv4/$repo"; \
      git init -q "/opt/dsv4/$repo"; \
      git -C "/opt/dsv4/$repo" remote add origin "https://github.com/RL-Align/$repo.git"; \
      git -C "/opt/dsv4/$repo" fetch --depth=1 origin "$commit"; \
      git -C "/opt/dsv4/$repo" checkout --detach -q FETCH_HEAD; \
      test "$(git -C "/opt/dsv4/$repo" rev-parse HEAD)" = "$commit"; \
      test -z "$(git -C "/opt/dsv4/$repo" status --porcelain)"; \
    done
COPY . /opt/recipes
ENV PATH="/opt/dsv4-venv/bin:${PATH}" \
    PYTHONPATH="/opt/dsv4/RL-Kernel:/opt/dsv4/verl:${PYTHONPATH}"
RUN set -eu; \
    if [ "$GPU_ARCH" = gfx950 ]; then \
      /bin/bash /opt/recipes/scripts/rebuild_gfx950.sh; \
    else \
      test "$GPU_ARCH" = gfx942; \
    fi
RUN /opt/dsv4-venv/bin/python -m py_compile \
      /opt/dsv4/verl/verl/experimental/rl_kernel/trainer.py \
      /opt/dsv4/RL-Kernel/rl_engine/integrations/engines/train/megatron/native_pipeline.py
WORKDIR /opt/recipes
