.PHONY: help install test lint format clean data validate features train evaluate monitor all

help:
	@echo "Organizational ML Governance Framework"
	@echo "======================================"
	@echo ""
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@echo "  install      Install dependencies"
	@echo "  data         Download and prepare raw data"
	@echo "  validate     Run data validation"
	@echo "  features     Build features from validated data"
	@echo "  train        Train models"
	@echo "  evaluate     Evaluate model performance"
	@echo "  monitor      Run drift detection and monitoring"
	@echo "  pipeline     Run full pipeline (data -> features -> train -> evaluate)"
	@echo "  test         Run all tests with coverage"
	@echo "  lint         Run linting (flake8)"
	@echo "  format       Format code (black, isort)"
	@echo "  clean        Remove generated files"
	@echo "  dashboard    Launch Streamlit dashboard"
	@echo "  all          Install, run pipeline, and test"

install:
	pip install -r requirements.txt
	pre-commit install

data:
	python scripts/run_pipeline.py --stage data

validate:
	python scripts/run_pipeline.py --stage validate

features:
	python scripts/run_pipeline.py --stage features

train:
	python scripts/run_pipeline.py --stage train

evaluate:
	python scripts/run_pipeline.py --stage evaluate

monitor:
	python scripts/run_pipeline.py --stage monitor

pipeline:
	python scripts/run_pipeline.py --stage all

test:
	pytest tests/ -v --cov=. --cov-report=html --cov-report=term

lint:
	flake8 . --max-line-length=100 --exclude=.git,__pycache__,venv,.venv

format:
	black .
	isort .

clean:
	rm -rf __pycache__
	rm -rf .pytest_cache
	rm -rf .coverage
	rm -rf htmlcov
	rm -rf outputs
	rm -rf logs/*.log
	find . -type d -name "__pycache__" -exec rm -rf {} +

dashboard:
	streamlit run dashboards/app.py

all: install pipeline test