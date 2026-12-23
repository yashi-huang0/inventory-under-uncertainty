# The operations demonstration of docs/OPERATIONS.md on synthetic data: no M5 file, no
# credentials and no network at run time. It is a way to run five commands, not a service.
#
#   docker build -t invopt-ops .
#   docker run --rm invopt-ops
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime, which the slim image does not have.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# pyproject.toml names README.md and LICENSE, so the build needs them. The config is read
# from the working directory, and with it configs/ml_tuned.yaml.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs

# The `ml` extra has LightGBM and scikit-learn, which the kept model needs. It also brings
# XGBoost and matplotlib, which these commands do not use.
RUN pip install ".[ml]"

# The commands write data/synthetic and reports/synthetic under /app.
RUN useradd --create-home invopt && chown invopt /app
USER invopt

# Synthetic data, one model fitted and kept, then three steps that fit nothing. The limit
# of 40 units is below what the 30 synthetic items want on a day, so it binds.
CMD invopt synthetic --overwrite \
    && invopt train --synthetic --model lgbm_negbin \
    && invopt predict --synthetic \
    && invopt replenish --synthetic --capacity 40 \
    && invopt monitor --synthetic
