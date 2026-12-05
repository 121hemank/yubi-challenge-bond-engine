FROM python:3.12.10-slim@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db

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

RUN pip install --no-cache-dir --no-deps --no-build-isolation .

CMD ["sh", "-c", "pytest -q && bondengine demo --data-dir data"]
