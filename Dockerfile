FROM python:3.13-slim AS builder

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml setup.py README.md LICENSE ./
COPY i2bs ./i2bs
RUN pip wheel --no-cache-dir --wheel-dir /wheels .

FROM python:3.13-slim

WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels

RUN useradd --system --no-create-home --uid 10001 i2bs \
    && mkdir -p /data/uploads && chown i2bs /data/uploads
USER i2bs

# Saving uploads is off unless I2BS_KEEP_UPLOADS is set (e.g. 1000); when on, they
# go here. Mount a volume so they survive redeploys.
ENV I2BS_ARCHIVE_DIR=/data/uploads

EXPOSE 32689

# Optional: mount a Minecraft client jar and point I2BS_JAR at it for the shape/color
# modes and real banner previews. Without it the web UI runs in its no-jar mode.
ENV I2BS_JAR=/assets/client.jar

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:32689/', timeout=4)"

CMD ["i2bs-web", "--host", "0.0.0.0", "--port", "32689"]
