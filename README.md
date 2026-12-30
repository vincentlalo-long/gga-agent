# gga-agent

Workspace for the Kaggle [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent) competition.

## Experiments

| Version | Notes | Approach | Status / Commit | Public LB |
|---|---|---|---|---|
| v1 | [basic-baseline](notebooks/basic-baseline/README.md) | Gemma 4 31B baseline | 47s startup | `0.075` |
| v2 | [drex-v2](notebooks/drex-v2/README.md) | Drex Max + control prior + stuck-escape | 3m39s startup | `0.083` |
| v3 | [v3-gemma4-actor-coach](notebooks/v3-gemma4-actor-coach/README.md) | Gemma 4 31B + crop + multi-frame + coach | 62s startup | `0.113` |
| v4 | [v3-sglang-actor-coach](notebooks/v3-sglang-actor-coach/README.md) | Qwen3.8-Flash-Next SGLang (no solvers) | 691s startup | `0.036` |
| v5 | [v5-pure-ozertuu](notebooks/v5-pure-ozertuu/README.md) | Pure Generalist Qwen3.8 (`ozertuu` stack) | 29s commit | `0.189` |
| v6 | [v6-hybrid-looks-lab](notebooks/v6-hybrid-looks-lab/README.md) | Hybrid B20+ (`Looks` + `Lab`, `MAXREQ=4`) | 363s smoke OK | `0.389` |
| v6.1 | [v6-hybrid-looks-lab](notebooks/v6-hybrid-looks-lab/README.md) | `v6` + pending-press + turn-scene guard | 29s commit, 8/8 tests | **`0.410`** |
| v6.2 | [v6-hybrid-looks-lab](notebooks/v6-hybrid-looks-lab/README.md) | `v6.1` + unlabelled CTL + `resume_t` + MeleePulse + read-only `np`/`cv2`/`s.arr` | 23s commit, 11/11 tests | *ready to submit* |
| v7.0 | [v7-b19-plus](notebooks/v7-b19-plus/README.md) | Hybrid B19+ (`Looks`, no `Lab`, `MAXREQ=2`, 6 fixes) | 127s commit, 12/12 tests | `0.355` |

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
