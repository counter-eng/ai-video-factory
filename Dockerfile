FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY assets ./assets
COPY examples ./examples
COPY modules ./modules
COPY generate.py generate_plan.py main.py produce.py produce_from_plan.py setup.py ./

RUN python -m pip install --upgrade pip \
    && python -m pip install .

VOLUME ["/app/output"]

CMD ["aivf-setup"]
