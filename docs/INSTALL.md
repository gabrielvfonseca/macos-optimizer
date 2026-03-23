# Installation

This document provides instructions for installing the ML Performance Optimizer.

## Requirements

*   macOS 12+ (Monterey or later)
*   Python 3.11+

## Installation Steps

### Via Homebrew (Recommended)

1.  **Tap the Homebrew repository:**
    ```bash
    brew tap gabrielvfonseca/macos-optimizer git@github.com:gabrielvfonseca/macos-optimizer.git
    ```
2.  **Install the package:**
    ```bash
    brew install macos-optimizer
    ```

After installation, follow the instructions provided by `brew info macos-optimizer` to set up the launchd service.

### Manual Installation

1.  **Clone the repository:**
    ```bash
    git clone git@github.com:gabrielvfonseca/macos-optimizer.git
    cd macos_optimizer
    ```
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **(Optional) Install PyTorch for Phase 2 RL:**
    ```bash
    pip install torch
    ```

## Running the Agent

You can run the agent in the foreground or as a background daemon.

### Foreground Mode

To run the agent in the foreground, use the following command:

```bash
python macos_optimizer/cli.py
```

### Background Daemon

To run the agent as a background daemon, use the following command:

```bash
python macos_optimizer/cli.py --daemon
```

To stop the daemon, use the following command:

```bash
python macos_optimizer/cli.py --stop
```

### macOS Service (`launchd`)

You can also run the agent as a macOS service using `launchd`.

1.  **Configure the service file:** Edit the paths in `com.mloptimizer.agent.plist` to match your environment.
2.  **Install and start the service:**
    ```bash
    cp com.mloptimizer.agent.plist ~/Library/LaunchAgents/
    launchctl load ~/Library/LaunchAgents/com.mloptimizer.agent.plist
    launchctl start com.mloptimizer.agent
    ```
3.  **Monitor logs:**
    ```bash
    tail -f /path/to/your/logs/agent.log
    ```
