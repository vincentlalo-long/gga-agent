# gga-agent

Workspace for the Kaggle [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent) competition.

## Experiments & Submissions

| Version | Notebook | Model / Approach | Public LB |
|---|---|---|---|
| v1 | `notebooks/basic-baseline/` | Gemma 4 31B (`transformers`, `REPLY_SECONDS=0`, 3-step history) | `0.075` |
| v2 | `notebooks/drex-v2/` | Drex Max 255-way Decision Model + Soft Control Prior + Visual Stuck-Escape + Smooth Key Hold | `0.083` |
| v3 (SGLang) | `notebooks/v3-sglang-actor-coach/` | Qwen3.8-Flash-Next (185 GB, SGLang) — hit 13 min startup wall (`23/38` shards), not submitted | *Skipped (startup timeout)* |
| v3 (Gemma 4) | `notebooks/v3-gemma4-actor-coach/` | Gemma 4 31B (~47s load) + Auto-Crop + 0–999 Ruler Overlay + Multi-Frame + Sequence Actor + Scheduled Mini-Coach + Stuck-Escape | *Queued* |

## Workflow

```bash
# Push Gemma 4 v3 to Kaggle (runs offline on NvidiaRtxPro6000)
kaggle kernels push -p notebooks/v3-gemma4-actor-coach --accelerator NvidiaRtxPro6000

# Check status & logs
kaggle kernels status nguyendanglong0708/gga-v3-gemma-4-actor-coach
kaggle kernels logs nguyendanglong0708/gga-v3-gemma-4-actor-coach

# Submit once COMPLETE
kaggle competitions submit -c generalist-gaming-agent -k nguyendanglong0708/gga-v3-gemma-4-actor-coach -v 1 -f submission.parquet -m "v3: Gemma 4 31B auto-crop + multi-frame + sequence + mini-coach"

# Check submission status / Public LB score
kaggle competitions submissions -c generalist-gaming-agent
```
