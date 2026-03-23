# Reference

This document provides a reference for the various components of the ML Performance Optimizer.

## CLI Commands

*   `python macos_optimizer/cli.py`: Run the agent in the foreground.
*   `python macos_optimizer/cli.py --daemon`: Run the agent as a background daemon.
*   `python macos_optimizer/cli.py --stop`: Stop the background daemon.
*   `python macos_optimizer/cli.py --status`: Print the current system state and model metrics.
*   `python macos_optimizer/cli.py --train`: Force the models to be retrained.

## Configuration (`config.yaml`)

The `config.yaml` file contains all the tunable parameters for the application.

### `thresholds`

*   `ram_critical_pct`: The RAM usage percentage at which to take aggressive action (default: 90%).

### `autonomy`

*   `auto_actions`: A list of actions that should be performed automatically.
*   `ask_actions`: A list of actions that require user confirmation.

### `whitelist`

*   A list of processes that should never be targeted by the agent.

### `cooldowns`

*   The minimum number of seconds between repeat actions.

## Models

### Phase 1: scikit-learn

*   **Regressor:** A `GradientBoostingRegressor` model that predicts RAM usage in the next 60 seconds.
*   **Classifier:** A `GradientBoostingClassifier` model that predicts the probability of a memory spike.

### Phase 2: PyTorch

*   A Reinforcement Learning policy that learns optimal strategies for managing system resources.
