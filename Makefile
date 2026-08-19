.PHONY: smoke test train

# Offline smoke: train on the bundled data/books.csv and serve /predict.
smoke:
	python scripts/smoke.py

test:
	python -m pytest -q

train:
	python -m src.train --config configs/default.yaml
