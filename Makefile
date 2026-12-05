IMAGE ?= bondengine:latest
PYTHON ?= python3

.PHONY: build test demo docker-test run clean

build:
	docker build -t $(IMAGE) .

test:
	$(PYTHON) -m pytest -q

demo:
	$(PYTHON) -m bondengine.cli demo --data-dir data

docker-test:
	docker run --rm $(IMAGE) pytest -q

run: build
	docker run --rm $(IMAGE) sh -c "pytest -q && bondengine demo --data-dir data"

clean:
	rm -rf .pytest_cache .hypothesis build dist *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
