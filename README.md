# gga-agent

Workspace for the Kaggle [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent) competition.

## Experiments

| Version | Notebook | Approach | Status / Commit | Public LB |
|---|---|---|---|---|
| v1 | `notebooks/basic-baseline/` | Gemma 4 31B baseline | 47s startup | `0.075` |
| v2 | `notebooks/drex-v2/` | Drex Max + control prior + stuck-escape | 3m39s startup | `0.083` |
| v3 | `notebooks/v3-gemma4-actor-coach/` | Gemma 4 31B + crop + multi-frame + coach | 62s startup | `0.113` |
| v4 | `notebooks/v3-sglang-actor-coach/` (v3) | Qwen3.8-Flash-Next SGLang (no solvers) | 691s startup | `0.036` (`60173457`) |
| v5 | `notebooks/v5-pure-ozertuu/` (v2) | Pure Generalist Qwen3.8 (`ozertuu` stack) | 29s commit | `0.189` (`60220607`) |
| v6 | `notebooks/v6-hybrid-looks-lab/` (v1) | Hybrid B20+ (`Looks` + `Lab`, `MAXREQ=4`) | 363s smoke OK | `0.389` (`60440666`) |
| v6.1 | `notebooks/v6-hybrid-looks-lab/` (v3) | `v6` + pending-press + turn-scene guard | 29s commit, 8/8 tests | **`0.410`** (`60489614`) |
| v7.0 | `notebooks/v7-b19-plus/` (v1) | Hybrid B19+ (`Looks`, no `Lab`, `MAXREQ=2`, 6 fixes) | 127s commit, 12/12 tests | *pending* (`60672549`) |

## Workflow

```bash
# Push to Kaggle (offline, RTX Pro 6000)
kaggle kernels push -p notebooks/v7-b19-plus --accelerator NvidiaRtxPro6000

# Check status & download outputs/logs
kaggle kernels status nguyendanglong0708/gga-v7-0-hybrid-b19-generalist-agent
kaggle kernels output nguyendanglong0708/gga-v7-0-hybrid-b19-generalist-agent -p outputs/v7

# Submit (quota: 1 submission/day UTC)
kaggle competitions submit -c generalist-gaming-agent -k nguyendanglong0708/gga-v7-0-hybrid-b19-generalist-agent -v 1 -f submission.parquet -m "v7.0: Hybrid B19+"

# Check LB scores
kaggle competitions submissions -c generalist-gaming-agent
```
