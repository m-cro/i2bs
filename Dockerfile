FROM python:3.13-slim

WORKDIR /app

# Install the package (and its pinned-by-range dependencies) from the checkout.
COPY pyproject.toml README.md LICENSE ./
COPY i2bs ./i2bs
RUN pip install --no-cache-dir .

RUN useradd --system --no-create-home --uid 10001 i2bs
USER i2bs

EXPOSE 32689

# Optional: mount a Minecraft client jar and point I2BS_JAR at it for the shape/color
# modes and real banner previews. Without it the web UI runs in its no-jar mode.
ENV I2BS_JAR=/assets/client.jar

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:32689/', timeout=4)"

CMD ["i2bs-web", "--host", "0.0.0.0", "--port", "32689"]
