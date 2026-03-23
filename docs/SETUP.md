# Setup

This document provides instructions for setting up the ML Performance Optimizer. For installation instructions, please refer to [INSTALL.md](INSTALL.md).

## Requirements

*   macOS 12+ (Monterey or later)
*   Python 3.11+

## Initial Setup (if not installed via Homebrew)

1.  **Clone the repository:**
    ```bash
    git clone git@github.com:gabrielvfonseca/macos-optimizer.git
    cd macos_optimizer
    ```
2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate
    ```
3.  **Install pre-commit hooks:**
    ```bash
    pre-commit install
    ```

## Configuration

All configuration is done in the `config.yaml` file. You can copy the example configuration file to get started:

```bash
cp config.yaml.example config.yaml
```

The configuration file is hot-reloaded, so you can make changes without restarting the agent.

## Running the Agent


You can run the agent in the foreground for debugging purposes:

```bash
python macos_optimizer/cli.py
```

To run the agent as a background daemon, use the following command:

```bash
python macos_optimizer/cli.py --daemon
```

To stop the daemon, use the following command:

```bash
python macos_optimizer/cli.py --stop
```
