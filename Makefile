PYTHON := .venv/bin/python
PYTHON_BOOTSTRAP ?= python3.11

.PHONY: submission setup

submission: setup
	$(PYTHON) -m ranking.predict_submission_tpe

setup:
	@test -x "$(PYTHON)" || "$(PYTHON_BOOTSTRAP)" -m venv .venv
	@$(PYTHON) -m pip install --disable-pip-version-check -q -r requirements-submission.txt
