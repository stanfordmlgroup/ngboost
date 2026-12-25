
install:
	pip install poetry==2.0.1 && poetry install

package:
	poetry build

publish: package
	source .env && poetry config pypi-token.pypi $$PYPI_TOKEN && poetry publish

lint:
	poetry run pre-commit run --hook-stage manual --all-files

test:
	poetry run pytest --slow -v

.PHONY: examples
examples:
	MPLBACKEND=Agg poetry run python examples/regression.py
	MPLBACKEND=Agg poetry run python examples/survival.py
	MPLBACKEND=Agg poetry run python examples/poisson.py
	MPLBACKEND=Agg poetry run python examples/classification.py
	MPLBACKEND=Agg poetry run python examples/multiclass_classification.py
	MPLBACKEND=Agg poetry run python examples/multivariate_normal.py
	MPLBACKEND=Agg poetry run python examples/sklearn_cv.py

clean:
	rm -rf dist/*
