# gga-agent

Workspace for the Kaggle [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent) competition.

## Experiments & Submissions

| Version | Notebook | Model / Approach | Public LB |
|---|---|---|---|
| v1 | `notebooks/basic-baseline/` | Gemma 4 31B (`transformers`, `REPLY_SECONDS=0`, 3-step history) | `0.075` |
| v2 | `notebooks/drex-v2/` | Drex Max 255-way Decision Model + Soft Control Prior + Visual Stuck-Escape + Smooth Key Hold | `0.083` |
| v3 | `notebooks/v3-sglang-actor-coach/` | Qwen3.8-Flash-Next (SGLang + MTP drafter) + Game-Area Auto-Crop + Multi-Frame Fast Actor + Async Thinking Coach | *Running / Pending* |

## Workflow

```bash
# Push v3 to Kaggle (runs offline on NvidiaRtxPro6000)
kaggle kernels push -p notebooks/v3-sglang-actor-coach --accelerator NvidiaRtxPro6000

# Check status & logs
kaggle kernels status nguyendanglong0708/gga-v3-sglang-actor-coach
kaggle kernels logs nguyendanglong0708/gga-v3-sglang-actor-coach

# Submit once COMPLETE
kaggle competitions submit -c generalist-gaming-agent -k nguyendanglong0708/gga-v3-sglang-actor-coach -v 1 -f submission.parquet -m "v3: SGLang Qwen3.8-Flash-Next Fast Actor + Async Coach"

# Check submission status / Public LB score
kaggle competitions submissions -c generalist-gaming-agent
```
