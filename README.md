# gga-agent

Workspace for the Kaggle [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent) competition.

## Experiments & Submissions

| Version | Notebook | Model / Approach | Smoke Test (`asteroid_capitalist`, 30s) | Public LB |
|---|---|---|---|---|
| v1 | `notebooks/basic-baseline/` | Gemma 4 31B (`transformers`, `REPLY_SECONDS=0`, 3-step history) | 47s startup · 31 turns · median 0.82s · 0 refused | `0.075` |
| v2 | `notebooks/drex-v2/` | Drex Max 255-way Decision Model + Soft Control Prior + Visual Stuck-Escape + Smooth Key Hold | 3m39s startup · 23 turns · median 1.02s · 0 refused | `0.083` |
| v4 (SGLang Qwen3.8) | `notebooks/v3-sglang-actor-coach/` (version 3) | Pure Generalist Qwen3.8-Flash-Next (125B MoE, 6B active + MTP drafter) + Auto-Crop + Multi-Frame Fast Actor + Async Thinking Coach | 691.2s startup · 35 turns · `actor_calls=35` · `coach_updates=2` · median 0.58s (max 1.75s) · 0 refused | **`0.036`** (ref `60173457`) |
| v5 (Pure Generalist) | `notebooks/v5-pure-ozertuu/` (version 2) | `ozertuu` Qwen3.8-Flash-Next stack (NO 4 sample solvers): Start Step + Off-by-one fix + `COMMIT_MAX_S=1.8` + `PLAN_EVERY_S=12.0` + `ACT_MAX_TOKENS=64` + Stateful Coach + AutoPILOT | 29s fast commit (`FULL_COMMIT=False`, BYOD CUDA image) | **`0.189`** (ref `60220607`) |
| v6 (Hybrid B20+) | `notebooks/v6-hybrid-looks-lab/` (version 1) | Hybrid Qwen3.8-Flash-Next (`MAXREQ=4`, `MAMBA_CACHE=32`): 4 Sample Solvers + B2 7 fixes + `Looks` + `LabWorker` (thread-safe, adaptive backoff, `LAB_PROTECT_S=12s`) + `Turn-Race` + Menu/A-B-A-B Recovery + Safe Swap | 363s SGLang startup (`FULL_COMMIT=True`, 8/8 unit tests PASS, live Actor + Coach OK, 229 tok/s peak decode) | **`0.389`** (ref `60440666`) |
| v6.1 (Hybrid B20+) | `notebooks/v6-hybrid-looks-lab/` (version 3) | `v6` + `OURS_CTL_PENDING_PRESS` (`<=0.6s` sequence press guard) + `OURS_TURN_SCENE_GUARD` (`BIG_CHANGE` drops stale `turn_ops`) + `Lab._round` exception-only rollback + `TURN_SETTLE_MAX_S=2.5` | 29s fast commit (`FULL_COMMIT=False`, 8/8 v6.1 unit tests PASS on Kaggle) | **Pending** (ref `60489614`) |
| v3 (Gemma 4) | `notebooks/v3-gemma4-actor-coach/` | Gemma 4 31B + Auto-Crop + 0–999 Ruler + Multi-Frame + Sequence Actor + Scheduled Mini-Coach + Stuck-Escape | 62s startup · 14 turns · median 1.75s (max 4.60s) · `coach_calls=1` · `multi_img=True` · 0 refused | **`0.113`** |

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
