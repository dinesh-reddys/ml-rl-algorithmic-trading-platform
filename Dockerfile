FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[server]"

EXPOSE 8000

CMD ["uvicorn", "trading_platform.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

