# ML Performance Optimizer

A self-learning background agent for macOS that monitors, predicts, and autonomously optimises system performance -- tuned for Python + AI/ML inference workflows.

---

## Installation via Homebrew (Recommended)

1.  **Tap the Homebrew repository:**
    ```bash
    brew tap gabrielvfonseca/macos-optimizer git@github.com:gabrielvfonseca/macos-optimizer.git
    ```
2.  **Install the package:**
    ```bash
    brew install macos-optimizer
    ```

After installation, follow the instructions provided by `brew info macos-optimizer` to set up the launchd service.

---

## Quick Start

If you're not using Homebrew, you can follow these steps:

```bash
# 1. Clone / place this folder somewhere permanent
cd ~/ml_optimizer

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Install PyTorch for Phase 2 RL
pip install torch

# 4. Start collecting data -- let it run for at least 24 hours
python agent.py

# 5. Check status anytime
python agent.py --status

# 6. Force retrain models manually
python agent.py --train
```

---

## File Structure

```
ml_optimizer/
|-- agent.py                  <- Main daemon -- run this
|-- collector.py              <- psutil sampling -> SQLite
|-- features.py               <- Feature engineering pipeline
|-- decisions.py              <- Prediction -> action mapping
|-- actions.py                <- System actions (kill, renice, notify)
|-- autonomy.py               <- Auto / Ask / Never gate
|-- config.yaml               <- All tunable settings (hot-reloaded)
|-- requirements.txt
|-- com.mloptimizer.agent.plist  <- macOS launchd service file
|-- models/
|   |-- phase1_sklearn.py     <- GradientBoosting regressor + classifier
|   +-- phase2_rl.py          <- PyTorch RL policy (activates after ~2 weeks)
|-- db/
|   +-- metrics.db            <- SQLite ring buffer (auto-created)
+-- logs/
    +-- agent.log             <- Rotating log (auto-created)
```

---

## How It Works

### Phase 1 (Days 1-21)

The agent collects snapshots every 5 seconds and builds a dataset of:
- RAM/CPU/swap per process, tagged as `ai_ml`, `build`, `ide`, or `other`
- Rolling statistics, trends, and time-of-day features

After ~100 snapshots (~8 minutes), it trains two scikit-learn models:
- **Regressor**: predicts RAM % in 60 seconds
- **Classifier**: probability of a memory spike (>80% RAM)

### Phase 2 (Week 3+)

Once 2+ weeks of labeled history accumulates, a PyTorch policy network bootstraps via behavioural cloning (imitating Phase 1 decisions), then continues training online with REINFORCE. The RL agent discovers optimal scheduling strategies specific to your exact workflow.

---

## Autonomy Model

| Action | Mode | Condition |
|--------|------|-----------|
| Send notification | **Auto** | Always |
| Renice AI/Python processes | **Auto** | Spike likely + rising RAM |
| Drop model cache (purge/SIGUSR1) | **Auto** | Swap > 0.5GB + RAM > 75% |
| Kill idle AI process | **Ask** | Critical RAM + idle proc found |
| Pause background job | **Ask** | Critical + build process running |

**Ask** actions show a macOS dialog with a 15-second timeout. No response = cancel.

---

## Tuning

Edit `config.yaml` -- changes are hot-reloaded every 60 seconds, no restart needed.

Key settings:
- `thresholds.ram_critical_pct` -- when to take aggressive action (default: 90%)
- `autonomy.auto_actions` -- move actions between auto/ask
- `whitelist` -- processes that are never targeted
- `cooldowns` -- minimum seconds between repeat actions

---

## Run as macOS Service (launchd)

```bash
# Edit paths in the plist first
nano com.mloptimizer.agent.plist

# Install
cp com.mloptimizer.agent.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.mloptimizer.agent.plist
launchctl start com.mloptimizer.agent

# Check it's running
launchctl list | grep mloptimizer

# View logs
tail -f logs/agent.log

# Stop
launchctl unload ~/Library/LaunchAgents/com.mloptimizer.agent.plist
```

---

## CLI Reference

```bash
python agent.py              # Run in foreground
python agent.py --daemon     # Run as background daemon
python agent.py --status     # Print system state + model metrics
python agent.py --train      # Force retrain now
python agent.py --stop       # Stop background daemon
```

---

## Phase 2 RL -- Manual Activation

```bash
# Install PyTorch first
pip install torch

# The agent auto-activates RL after min_episodes_to_activate (default: 500)
# To check RL status:
python agent.py --status
# Look for "Phase 2 RL: ACTIVE"
```

---

## Requirements

- macOS 12+ (Monterey or later)
- Python 3.11+
- ~50MB disk space for 7 days of metrics
- No root required (some actions like `purge` are skipped without sudo)
