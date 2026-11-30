# The evaluation Job image: the Part B suite and the Part C gate, nothing else (no model, no OCR).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN useradd --system --uid 10001 --no-create-home appuser
WORKDIR /app
RUN pip install httpx pyyaml
COPY eval ./eval
COPY scripts/eval_job.sh ./scripts/eval_job.sh
USER 10001
CMD ["sh", "scripts/eval_job.sh"]
