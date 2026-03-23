# Architecture

The ML Performance Optimizer is designed with a modular architecture, separating concerns into distinct components. This allows for easier maintenance, testing, and extension of the system.

## Core Components

*   **Collector (`collector.py`):** This component is responsible for gathering system metrics. It uses the `psutil` library to collect data on CPU, memory, and swap usage for each process. The collected data is stored in a SQLite database.

*   **Feature Engineering (`features.py`):** This component takes the raw data from the collector and transforms it into features that can be used by the machine learning models. This includes creating rolling statistics, trends, and time-of-day features.

*   **Models (`models/`):** This directory contains the machine learning models.
    *   **Phase 1 (`phase1_sklearn.py`):** A Gradient Boosting model from scikit-learn is used to predict future RAM usage and the probability of a memory spike.
    *   **Phase 2 (`phase2_rl.py`):** A Reinforcement Learning model using PyTorch is used to learn optimal strategies for managing system resources.

*   **Decisions (`decisions.py`):** This component takes the predictions from the models and decides what actions to take. The decisions are based on a set of rules defined in the `config.yaml` file.

*   **Actions (`actions.py`):** This component executes the actions decided by the decision component. This includes sending notifications, renicing processes, and killing processes.

*   **Autonomy (`autonomy.py`):** This component determines whether an action should be performed automatically, require user confirmation, or be disabled. The autonomy levels are defined in the `config.yaml` file.

*   **CLI (`cli.py`):** This is the main entry point for the application. It provides a command-line interface for running the agent, checking its status, and performing other administrative tasks.

*   **Configuration (`config.yaml`):** This file contains all the tunable parameters for the application. It is hot-reloaded, so changes can be made without restarting the agent.

## Data Flow

1.  The **Collector** gathers system metrics and stores them in the SQLite database.
2.  The **Feature Engineering** component processes the raw data into features.
3.  The **Models** use the features to make predictions about future system performance.
4.  The **Decisions** component uses the predictions to decide what actions to take.
5.  The **Autonomy** component determines whether the actions should be performed automatically or require user confirmation.
6.  The **Actions** component executes the actions.
