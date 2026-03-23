#!/bin/bash
# train_model.sh

export PYTHONPATH=$(pwd)
venv/bin/python -m macos_optimizer.cli --train
