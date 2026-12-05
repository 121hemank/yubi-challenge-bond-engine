FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.lock

COPY src ./src
COPY tests ./tests
COPY data ./data
COPY benchmarks ./benchmarks
COPY README.md ./

RUN pip install --no-cache-dir --no-deps .

CMD ["sh", "-c", "pytest -q && bondengine demo"]
