# gga-agent

Workspace for the Kaggle [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent) competition.

## Experiments & Submissions

| Version | Notebook | Model / Approach | Public LB |
|---|---|---|---|
| v1 | `notebooks/basic-baseline/` | Gemma 4 31B (`transformers`, `REPLY_SECONDS=0`, 3-step history) | `0.075` |
| v2 | `notebooks/drex-v2/` | Drex Max 255-way Decision Model + Soft Control Prior + Visual Stuck-Escape + Smooth Key Hold | *Pending* |

## Workflow

```bash
# Push Drex Max v2 to Kaggle (runs offline on NvidiaRtxPro6000)
kaggle kernels push -p notebooks/drex-v2 --accelerator NvidiaRtxPro6000

# Check status & logs
kaggle kernels status nguyendanglong0708/gga-drex-max-v2
kaggle kernels logs nguyendanglong0708/gga-drex-max-v2

# Submit once COMPLETE (single line — avoid trailing spaces after backslashes)
kaggle competitions submit -c generalist-gaming-agent -k nguyendanglong0708/gga-drex-max-v2 -v 1 -f submission.parquet -m "Drex Max v2: control prior + stuck-escape"

# Check submission status / Public LB score
kaggle competitions submissions -c generalist-gaming-agent
```
