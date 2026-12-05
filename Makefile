IMAGE ?= bondengine:latest
PYTHON ?= python3

.PHONY: build test docker-test run clean

build:
	docker build -t $(IMAGE) .

test:
	$(PYTHON) -m pytest -q

docker-test:
	docker run --rm $(IMAGE) pytest -q

run: build
	docker run --rm $(IMAGE) pytest -q

clean:
	rm -rf .pytest_cache .hypothesis build dist *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
