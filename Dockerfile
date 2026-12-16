FROM python:3.11-slim-bookworm

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-submission.txt ./
# Ставим CPU-версию PyTorch без библиотек CUDA.
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu \
        "$(grep '^torch==' requirements-submission.txt)" \
    && python -m pip install -r requirements-submission.txt

COPY ranking/ ./ranking/
COPY pack_submission.py ./
CMD ["python", "-m", "ranking.predict_submission_tpe"]
