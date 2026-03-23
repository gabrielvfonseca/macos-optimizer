# Overview

The ML Performance Optimizer is a self-learning background agent for macOS that monitors, predicts, and autonomously optimises system performance. It is specifically tuned for Python and AI/ML inference workflows.

## How It Works

The agent operates in two phases:

### Phase 1: Initial Learning (Days 1-21)

For the first three weeks, the agent collects snapshots of system metrics every 5 seconds. This data is used to train two scikit-learn models:

*   A **regressor** that predicts RAM usage in the next 60 seconds.
*   A **classifier** that predicts the probability of a memory spike (>80% RAM).

### Phase 2: Reinforcement Learning (Week 3+)

After two weeks of data collection, the agent bootstraps a PyTorch-based Reinforcement Learning (RL) policy using behavioral cloning from the Phase 1 decisions. The RL agent then continues to learn and improve online using the REINFORCE algorithm, discovering optimal scheduling strategies specific to your workflow.

## Autonomy Model

The agent's actions are governed by an autonomy model defined in `config.yaml`. The autonomy levels are:

*   **Auto:** Actions that are always performed automatically (e.g., sending notifications).
*   **Ask:** Actions that require explicit user confirmation via a system dialog (e.g., killing a process).
*   **Never:** Actions that are disabled.

## Key Features

*   **Self-learning:** The agent learns and adapts to your specific workflow over time.
*   **Autonomous:** The agent can automatically take actions to optimize system performance.
*   **Tunable:** All settings are configurable in the `config.yaml` file, which is hot-reloaded.
*   **Lightweight:** The agent has a small footprint and does not require root access.
