#!/bin/bash
# run_tests.sh

export PYTHONPATH=$(pwd)
venv/bin/python -m pytest tests "$@"
