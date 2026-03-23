#!/bin/bash
# lint.sh

export PYTHONPATH=$(pwd)
venv/bin/pylint macos_optimizer/core macos_optimizer/utils macos_optimizer/cli.py "$@"
