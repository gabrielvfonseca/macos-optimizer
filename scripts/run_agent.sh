#!/bin/bash
# run_agent.sh

export PYTHONPATH=$(pwd)
venv/bin/python -m macos_optimizer.cli "$@"
