# gga-agent

Workspace for the Kaggle [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent) competition.

## Setup

- Local Kaggle CLI is installed via `uv tool` (`kaggle`).
- Competition data (`gga/`, `kaggle_evaluation/`, `assets/`, `kit/`) and model weights are excluded from Git via `.gitignore`.

## Useful Commands

```bash
# Download competition files (after accepting rules on Kaggle)
kaggle competitions download -c generalist-gaming-agent -p data/

# Local test (from dataset root with Playwright + Chromium)
GGA_HEADLESS=1 python -m gga.game --game off_line --agent path/to/agent.py --minutes 1
```
