FROM python:3.12.16-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.lock .
RUN apt-get update && apt-get install -y --no-install-recommends gosu \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir -r requirements.lock \
    && useradd --system --uid 10001 --create-home app
COPY --chown=app:app rag ./rag
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint
RUN mkdir -p data/uploads && chown -R app:app /app/data
RUN chmod 755 /usr/local/bin/docker-entrypoint
ENTRYPOINT ["/usr/local/bin/docker-entrypoint"]
EXPOSE 8000
CMD ["uvicorn", "rag.main:app", "--host", "0.0.0.0", "--port", "8000"]
