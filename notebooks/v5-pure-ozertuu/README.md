# Version v5: Pure Generalist Qwen3.8-Flash-Next (Stateful Coach and AutoPILOT)

Technical documentation for version **v5 (`v5-pure-ozertuu`)** of the Generalist Gaming Agent (GGA) project, implemented in [gga-v5-pure-generalist-qwen38.ipynb](./gga-v5-pure-generalist-qwen38.ipynb) with execution metadata in [kernel-metadata.json](./kernel-metadata.json). This version establishes the **Pure Generalist** benchmark (zero handwritten solvers for the 4 public sample games), achieving **Public LB `0.189`** (a **5.25x** increase over v4's `0.036`) while reducing notebook commit time to **29 seconds**.

## 1. Problem Statement and Design Motivation

In the GGA benchmark, an agent plays a sequence of unseen browser games at a fixed observation cadence of $5\,\mathrm{Hz}$ ($200\,\mathrm{ms}$ per step) in real time without pausing the environment for inference. In v4 (`v3-sglang-actor-coach`, Public LB `0.036`, `691s` startup), running Qwen3.8-Flash-Next on SGLang without sample solvers exposed four structural bottlenecks:

1. **Confounded evaluation signal between Public LB and Private LB**: The public test set contains $16$ games, including $4$ known sample games. Adding $4$ handwritten pixel solvers inflates Public LB by roughly $0.18$ to $0.25$ points while contributing zero gain to Private LB (which excludes the $4$ sample games). Version v5 (Option A) removes `solvers/` and the `Dispatch` router entirely so that $100\%$ of games run through a single generalist agent, `StartStepAgent(QwenAgent)`, measuring pure generalization directly on the leaderboard.
2. **Off-by-one input attribution and premature sequence truncation**: In the previous Actor/Coach loop, any input sent at step $t_{k-1}$ only took effect at the next grid point $t_k$. As a result, screen-change logs, no-op memory (`noop`), and loop detection were shifted by one step. At the same time, calling the Actor every $\approx 0.4\,\mathrm{s}$ immediately overwrote the active program, preventing multi-step sequences longer than $0.4\,\mathrm{s}$ from completing.
3. **Insufficient VLM control bandwidth for real-time action games**: A local latency benchmark on `off_line` recorded in the notebook shows that a perfect scripted player drops from `0.825` ($0\,\mathrm{s}$ delay) to `0.259` ($0.4\,\mathrm{s}$ delay) and `0.118` ($1.25\,\mathrm{s}$ delay). A $\approx 2\,\mathrm{Hz}$ VLM decision rate is too slow for shooters, bullet dodging, driving, or paddle games; conversely, turn-based mouse games break when a continuously firing Actor injects blind clicks.
4. **SGLang startup overhead and infrastructure fragility on RTX Pro 6000**: Installing wheelhouses and recompiling SM120 CUDA kernels prolonged startup and risked hitting Kaggle's $15$-minute inference server deadline.

To address all four bottlenecks together, v5 integrates architectural components from the public GGA ecosystem (`ozertuu`, `kindasomethin`, `kozykappa`, `lightningv08`, `nihilisticneuralnet`, `dfranzen`) around five pillars: the `StartStepAgent` opening-screen wrapper, `run_entry`/`next_entry` phase alignment with a dynamic program commit window, a Stateful 64k Thinking Coach backed by prefix-cached `CoachConvo`, Turn Mode v2, and a closed-loop $5\,\mathrm{Hz}$ Python AutoPILOT controller.

## 2. Mathematical Formulation and System Architecture

### 2.1. Pure Generalist Public LB and Private LB Decomposition

Let $s_i \in [0, 1]$ denote the capped normalized score of game $i$ between the no-op baseline ($0$) and human performance ($1$). The Public LB suite partitions into $\mathcal{S}_{\mathrm{pub}} = \mathcal{S}_{\mathrm{sample}} \cup \mathcal{S}_{\mathrm{hidden}}$, where $\lvert \mathcal{S}_{\mathrm{sample}} \rvert = 4$, $\lvert \mathcal{S}_{\mathrm{hidden}} \rvert = 12$, and $\lvert \mathcal{S}_{\mathrm{pub}} \rvert = 16$. The final ranking suite $\mathcal{S}_{\mathrm{priv}}$ satisfies $\mathcal{S}_{\mathrm{priv}} \cap \mathcal{S}_{\mathrm{sample}} = \emptyset$.

For a hybrid agent equipped with $4$ hardcoded sample solvers attaining $s_i^{\mathrm{solver}} \approx 1$, the Public LB score is dominated by a component that does not transfer to Private LB:

$$
\mathrm{LB}_{\mathrm{pub}}^{\mathrm{hybrid}} = \frac{1}{16}\left(\sum_{i \in \mathcal{S}_{\mathrm{sample}}} s_i^{\mathrm{solver}} + \sum_{j \in \mathcal{S}_{\mathrm{hidden}}} s_j^{\mathrm{gen}}\right) \approx \frac{4}{16} + \frac{12}{16}\bar{s}_{\mathrm{hidden}}^{\mathrm{gen}}
$$

In v5, all $4$ sample solvers are removed, so every game executes the generalist policy $s_i = s_i^{\mathrm{gen}}$:

$$
\mathrm{LB}_{\mathrm{pub}}^{\mathrm{v5}} = \frac{1}{16}\sum_{i=1}^{16} s_i^{\mathrm{gen}} = 0.189
$$

The entire `0.189` score therefore represents pure generalist signal, directly quantifying the architectural jump from v4 (`0.036`) without hardcoded score offsets from the $4$ sample games.

### 2.2. Off-by-One Phase Alignment at Lockstep Grid Points

The GGA environment steps on a lockstep grid with interval $\Delta t_{\mathrm{grid}} = 0.2\,\mathrm{s}$ at timestamps $t_0 < t_1 < \dots < t_k$. At timestamp $t_k$, the agent receives RGB frame $I_k$, downsamples it to a grayscale thumbnail $S_k \in [0, 1]^{54 \times 96}$ (`_small`), and measures both inter-step frame change and intra-window motion $m_k$ (from `obs.frames`):

$$
\delta_k = \frac{1}{54 \times 96}\sum_{u,v}\left\lvert S_k(u,v) - S_{k-1}(u,v)\right\rvert, \qquad \alpha_k = \max(\delta_k, m_k)
$$

Because an action $a_{k-1}$ emitted while processing $o_{k-1}$ only begins executing at the next grid point $t_k$, the visual change $(\delta_k, \alpha_k)$ observed at $t_k$ belongs to the active program $e_{\mathrm{run}}$ (`run_entry`) that ran over $[t_{k-1}, t_k)$, not to $e_{\mathrm{next}}$ (`next_entry`, just dispatched at $t_{k-1}$). Letting $c_{\mathrm{run}}$ and $a_{\mathrm{run}}$ denote the `.change` and `.active` fields of `run_entry`, `QwenAgent._step()` executes a two-register shift:

$$
\begin{aligned}
c_{\mathrm{run}} &\leftarrow \max(c_{\mathrm{run}},\; \delta_k), & a_{\mathrm{run}} &\leftarrow \max(a_{\mathrm{run}},\; \alpha_k) \\
\mathrm{if}\; e_{\mathrm{next}} \neq \varnothing:\quad & \mathrm{finalize}(e_{\mathrm{run}}), & (e_{\mathrm{run}}, e_{\mathrm{next}}) &\leftarrow (e_{\mathrm{next}}, \varnothing)
\end{aligned}
$$

Inside `_finish(e_run)`, only when $a_{\mathrm{run}} < \varepsilon_{\mathrm{frozen}} = 0.004$ (`FROZEN_EPS`) is the command recorded in the no-op set $\mathcal{N}(h(S_{k-1}))$ indexed by the coarse hash `_screen_key` ($9 \times 16$ grid, $8$-level quantization). Separating `run_entry` from `next_entry` eliminates the one-step lag in `_log_text`, no-op warnings, and `_looping()` detection.

### 2.3. EMA Latency Estimation and Program Commit Window

When `next_entry` promotes to `run_entry` at timestamp $t_k$, the realized dispatch-to-start latency is $\ell_k = t_k - t_{\mathrm{send}}(e_{\mathrm{run}})$. The agent tracks this latency with a clipped exponential moving average (EMA):

$$
\hat{\ell}_k = \operatorname{clip}\!\Big(0.7\,\hat{\ell}_{k-1} + 0.3\,(t_k - t_{\mathrm{send}}(e_{\mathrm{run}})),\; 0.2,\; 1.5\Big), \qquad \hat{\ell}_0 = 0.4\,\mathrm{s}
$$

For each `sequence` compiled by `Compiler.sequence()`, the committed duration counts only the timed prefix $T_{\mathrm{committed}} = \max(0, T_{\mathrm{total}} - T_{\mathrm{open}})$ (excluding any trailing open-ended `hold`, which lasts `TRAIL_HOLD_MS = 1600` ms) and is capped at `COMMIT_MAX_S = 1.8` s:

$$
t_{\mathrm{commit}} = t_k + \min\!\left(\frac{T_{\mathrm{committed}}}{1000},\; 1.8\right)
$$

On subsequent observations at time $t$, the agent lets the active program run undisturbed by returning `Action('skip')` (`mode = 'commit'`, `pad = 0.0`) while the following condition holds:

$$
t + \hat{\ell}_k < t_{\mathrm{commit}} - \epsilon \quad \wedge \quad \delta_k \le \Delta_{\mathrm{big}} \quad \wedge \quad \neg r_k
$$

where $\epsilon = 0.05\,\mathrm{s}$ is the safety margin, $\Delta_{\mathrm{big}} = 0.22$ (`BIG_CHANGE`) is the scene-cut threshold, and $r_k$ indicates an action refusal by the environment. Subtracting $\hat{\ell}_k$ wakes the VLM Actor early enough for the next reply to land right as the committed segment ends, while still aborting immediately on scene transitions or refused actions.

### 2.4. AutoPILOT 5 Hz Control Bandwidth vs. VLM Actor ~2 Hz Rate

In live VLM Actor mode, each cycle incurs inference latency plus the synchronization pad `ACT_SECONDS = 0.25` s (typically yielding $T_{\mathrm{act}} \approx 0.4$ to $0.5\,\mathrm{s}$), limiting closed-loop control bandwidth to:

$$
f_{\mathrm{act}} = \frac{1}{T_{\mathrm{act}}} \approx 2.0\text{ to }2.5\,\mathrm{Hz} < f_{\mathrm{grid}} = \frac{1}{\Delta t_{\mathrm{grid}}} = 5.0\,\mathrm{Hz}
$$

By contrast, a Coach-authored Python `control(s)` function runs on CPU at every grid point under an execution budget of $\tau_{\mathrm{ctl}} \le 0.12\,\mathrm{s} < \Delta t_{\mathrm{grid}}$ with zero padding (`pad = 0.0`), restoring the full $f_{\mathrm{ctl}} = 5.0\,\mathrm{Hz}$ bandwidth ($2.0\times$ to $2.5\times$ faster than the Actor).

To track objects at $5\,\mathrm{Hz}$, `CtlTracker` estimates global camera shift $(\Delta x_c, \Delta y_c)$ between consecutive grayscale frames weighted by a Hanning window $W$ via 2D FFT phase correlation (`ctl_scene_shift`):

$$
R(u, v) = \frac{\mathcal{F}\!\left(W \cdot \tilde{I}_k\right) \cdot \mathcal{F}\!\left(W \cdot \tilde{I}_{k-1}\right)^*}{\left\lvert \mathcal{F}\!\left(W \cdot \tilde{I}_k\right) \cdot \mathcal{F}\!\left(W \cdot \tilde{I}_{k-1}\right)^* \right\rvert + 10^{-9}}
$$

For each object track matched by color and size, scroll-compensated motion is $\mathbf{r}_k = (\Delta x_k - \Delta x_c, \Delta y_k - \Delta y_c)$. Player identification (`s.me()`) selects the track with maximum Pearson correlation (at lag $0$ or $1$) between directional key vector $\mathbf{u}_k \in \mathbb{R}^2$ and $\mathbf{r}_k$, requiring $r \ge 0.75$ (`CTL_ME_R`), motion gain $\ge 2.0$, at least `CTL_ME_N = 10` observations, and `CTL_ME_EV = 3` key changes. For intercepting moving targets, `s.lead(blob, dt)` computes a smoothed velocity $\mathbf{v}_k = \frac{2\mathbf{v}_{\mathrm{cur}} + \mathbf{v}_{\mathrm{prev}}}{3}$ (valid only when $0.08 \le \Delta t \le 0.85\,\mathrm{s}$) to predict the lead position on the $0$ to $999$ coordinate grid:

$$
\hat{\mathbf{p}}(t + \Delta t) = \operatorname{clip}\!\Big(\operatorname{round}\!\big(\mathbf{p}(t) + \operatorname{clip}(\mathbf{v}_k \cdot \min(\Delta t, 0.45),\; -100,\; 100)\big),\; 0,\; 999\Big)
$$

### 2.5. End-to-End Control Flow

```mermaid
flowchart LR
    OBS["Observation 5 Hz (RGB frame + info)"] --> SS["StartStepAgent (o1_agent + o1_perception)"]
    SS -->|"on_menu and gate open"| MENU["o1_actions start_candidates"]
    SS -->|"in-game"| TRACK["Crop + Delta + run_entry/next_entry + CtlTracker"]
    TRACK --> COACH_Q["BackgroundCoach (Async Thread, CoachConvo 64k)"]
    COACH_Q -->|"notes + MODE + CODE"| TRACK
    TRACK -->|"ctl active (5 Hz)"| CTL["AutoPILOT control(s) + ctl_trial"]
    TRACK -->|"MODE: turns + mouse"| TURN["Turn Mode v2 (turn / turn-wait)"]
    TRACK -->|"t + lat_est < t_commit - 0.05"| SKIP["Commit Window (Action skip)"]
    TRACK -->|"live fallback (~2 Hz)"| ACT["VLM Actor (1024px + Grid, 64 tok)"]
    CTL --> COMP["Compiler (sequence / single tool)"]
    TURN --> COMP
    ACT --> COMP
    MENU --> ENV["GGA Browser Runtime"]
    SKIP --> ENV
    COMP --> ENV
```

## 3. Implementation Details

### 3.1. Opening-Screen Wrapper (`StartStepAgent`)

The `StartStepAgent(QwenAgent)` layer described in the notebook is implemented in cell 20 via `Agent(TwoTierAgent)` inheriting from `o1_agent.py`, wrapping `MODEL_AGENT = QwenAgent` and built from three modules written under `/kaggle/working/o1/`:

- **`o1_perception.py` (`Scene`)**: Downsamples frames to `GRID = (96, 60)` using `NEAREST` interpolation to preserve thin stroke colors; quantizes each RGB channel to $8$ levels (`>> 5`) to extract `ink()` layout masks (filtering background buckets covering at least `INK_SHARE = 0.10` of the frame and requiring at least `MIN_INK = 0.01` foreground share); computes menu overlap `ink_match(menu)` and $64$-bin color histogram `distance()`.
- **`o1_actions.py` (`start_candidates`, `InputState`)**: Parses the game's `controls` text for start keys (`Space`, `Enter`, uppercase keys paired with `start/play/restart/continue`) and generates a top-down click sweep `START_CLICK_GRID` starting along the center column ($x \in \{50, 30, 70\}\%$, $y \in \{20, 26, \dots, 92\}\%$).
- **`o1_agent.py` (`TwoTierAgent`) and cell 20 gating**: Captures the opening screen within `OPENING_WINDOW_S = 3.0` s using `MENU_MATCH = 0.6`, emitting start candidates every `START_EVERY = 2` steps during the first `START_PATIENCE_S = 10.0` s. Cell 20 restricts menu probes to periods when `ctl` is inactive, `turn_hold` is off, and either `obs.elapsed_s <= PROBE_OPEN_S` (`15.0` s) or `coach_reads_menu(notes)` matches `MENU_SCREEN_RE`.

### 3.2. SGLang Server Configuration and BYOD Docker Patch

SGLang runs on the Pennyroyal v2.5.3 fork (`dfranzen/pennyroyal-v253`) inside an isolated CPython 3.12 virtual environment (`/tmp/sgl-intel/venv`), separated from Kaggle's Python 3.13 runtime. To avoid compiling kernels from scratch, cell 9 unpacks the prebuilt runtime and SM120 CUDA cache (`sgl-intel-prebuilt.tar*`) from `ozertuu/gga-0-397-sglang-cache-builder`, preloads model weights in a background thread pool (`threads = 8`), and warms ViT kernels at two Actor aspect ratios: `1024x640` (16:10) and `1024x576` (16:9).

| Parameter / Component | Value in v5 | Technical Role |
|---|---|---|
| Target model (`FLASH_MODEL_DIR`) | `intel-qwen3.8-flash-next-w4a16-autoround` | Qwen3.8-Flash-Next 125B MoE (6B active), AutoRound INT4 |
| Draft model (`FLASH_DRAFT_DIR`) | `albucino-qwen3-8-flash-next-drafter` | MTP INT4 group32 drafter (`NEXTN`), `SPEC_STEPS = 3`, `FRSPEC = True` (`hot_tokens_64k.pt`) |
| `CTX` / `CHUNK` / `MAX_PREFILL` | `65536` / `8192` / `16384` | Context capacity supporting Coach threads up to ~44k tokens |
| `MEMFRAC` / `MAXREQ` / `CUDAGRAPH_MAXBS` | `0.94` / `2` / `2` | Reserves 1 slot for Actor and 1 slot for Background Coach with CUDA Graphs |
| `KVDTYPE` / `SSM_DTYPE` / `LINEAR_BACKEND` | `fp8_e4m3` / `bfloat16` / `flashinfer` | Reduces KV-cache VRAM and accelerates Mamba/Linear Attention layers |
| `MAMBA_CACHE` / `MAMBA_RADIX` / `schedule-policy` | `16` / `extra_buffer` / `lpm` | Preserves Mamba/KV prefix reuse for `CoachConvo` (`mamba-track-interval = 64`) |
| `GDN_MTP_CACHE_MODE` / `SPEC_ACCEPT_*` | `none` / `1.0` (single & acc) | Speculative decoding settings preserving exact greedy outputs |
| Hardware (`machine_shape`) | `NvidiaRtxPro6000` (`TORCH_CUDA_ARCH_LIST=12.0`) | Blackwell SM120 GPU, offline execution (`enable_internet = false`) |
| Startup deadline (`SERVE_AT_S`) | `810` s (`13.5 * 60`) | Forces `GGAInferenceServer` readiness before the 15-minute hard cap |

**BYOD CUDA Docker patch and 29-second fast commit**:
In commit `d5bc718`, the default Kaggle base image (`gcr.io/kaggle-images/python@sha256:17b2fc7f...`) was replaced with a verified RTX Pro 6000 CUDA-compatible BYOD image (`gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435`). Setting `FULL_COMMIT = False` lets standard commits skip SGLang initialization and finish in **29 seconds**, while competition reruns (`KAGGLE_IS_COMPETITION_RERUN=1`) set `RERUN = True`, unconditionally launching SGLang up to `SERVE_AT_S = 810` s with `BackendManager` supporting up to $2$ automatic restarts on server failure.

### 3.3. Actor, Stateful 64k Coach, and Turn Mode v2 Parameters

| Subsystem | Source Constant | Value | Implementation Notes |
|---|---|---|---|
| **Actor** | `ACT_SECONDS` / `ACT_MAX_TOKENS` | `0.25` s / `64` | Increased from `56` to `64` tokens; stop on `\n`, `temperature = 0.0`, `enable_thinking = False`, `15` s timeout |
| **Actor** | `COMMIT_MAX_S` / `TRAIL_HOLD_MS` / `MAX_PROGRAM_MS` | `1.8` s / `1600` ms / `5000` ms | Raised commit cap from `1.5` s to `1.8` s; trailing open `hold` excluded from `committed_ms` |
| **Actor** | `IMG_SIDE` / `UPSCALE_TO` / `GRID_OVERLAY` | `1024` px / `448` px / `True` | Game-area crop (`CROP_TOL = 20`, `CROP_MIN_CUT = 0.15`, `CROP_MIN_SIDE = 0.2`, `CROP_MARGIN = 0.03`), up to $3\times$ `NEAREST` upscale, cached 0 to 999 grid |
| **Actor** | `FROZEN_EPS` / `BIG_CHANGE` / `UNSTICK_AFTER` | `0.004` / `0.22` / `6` | Falls back to `repeat` (`_last_good`) on parse error when `frozen < 3`; interleaves 10 `UNSTICK` probes on menu stall or `frozen >= 60` |
| **Coach** | `PLAN_EVERY_S` / `PLAN_MIN_GAP_S` / `CTL_PLAN_EVERY_S` | `12.0` s / `6.0` s / `6.0` s | Tightened `PLAN_EVERY_S` from `15.0` s to `12.0` s; triggers early on `frozen >= 3`, `delta > 0.22`, or `_looping()` |
| **Coach** | `COACH_THINK` / `PLAN_MAX_TOKENS` / `COACH_STALE_S` | `2000` / `1000` / `75.0` s | `temperature = 0.6`, `top_p = 0.95`, `top_k = 20`, `preserve_thinking = True`, `150` s timeout; non-thinking fallback (`60` s timeout) |
| **CoachConvo** | `CONVO_TRIM_AT` / `CONVO_KEEP_PAIRS` | `44000` tok / `3` pairs | Keeps prefix intact between trims; on trim, drops images from `kept[:-2]` and prepends `brief` + `journal` (`JOURNAL_N = 8`, up to `4000` chars) |
| **Coach Visual** | `_plan_images` / `DIFF_EPS` / `DIFF_MIN_SHARE` | `-8s, -3s, NOW` / `24` / `0.0005` | 3 frames on turn 1, `imgs[-2:]` thereafter, plus pre-cut `big_before` frame and `CHANGES` diff image |
| **Turn Mode v2** | `TURN_SETTLE_S` / `TURN_SETTLE_MAX_S` | `0.8` s / `3.0` s | Activates only when `MODE: turns` uses mouse actions (`click/clicks/drag/hold+buttons`) and `ctl` is off; waits for 3 still ticks or `3.0` s extra |
| **Turn Mode v2** | `TURN_QUIET_S` / `TURN_LIVE_EPS` | `3.0` s / `0.008` | Warns Coach if screen changes by more than $0.8\%$ after `3.0` s idle; releases turn hold after `COACH_STALE_S + 15.0 = 90.0` s |

A key guard in Turn Mode v2 is `coach_reply_can_act`: if a major scene change (`delta > BIG_CHANGE`) occurs while a background Coach call is in flight, this flag flips to `False` so the late reply only updates `notes` and `journal` without activating `ctl` or `turn_hold` on the new scene.

### 3.4. AutoPILOT Closed-Loop Controller (`CtlState`, `ctl_trial`, Sandbox)

When the Coach emits a `def control(s):` block inside `CODE:`, the system compiles it via `ctl_compile()` and dry-runs it with `ctl_trial()` over `ctl_samples` (the 3 most recent `ctl_view` frames) before live activation. Any command rejected by `parse_program` or raising a runtime exception during dry-run is blocked, and the diagnostic reason is reported back to the Coach through `self.ctl_note`.

| Config Group | Source Constant | Value | Control Behavior |
|---|---|---|---|
| **Image View** | `CTL_SIDE` / `CTL_CELL` / `CTL_TOL` | `256` px / `4` px / `30` | Block downsampling keeps pixel farthest from dominant background; 8-connected components over $4 \times 4$ px cells |
| **Tracking & Motion** | `CTL_STATIC_S` / `CTL_TRACK_R` / `CTL_SHIFT_MIN` | `5.0` s / `120` / `0.12` | Marks `blob.static` ($\ge 90\%$ pixels static for 5 s); track association radius 120 grid units; phase-correlation peak floor |
| **Player ID `s.me()`** | `CTL_ME_N` / `CTL_ME_EV` / `CTL_ME_R` | `10` / `3` / `0.75` | Requires 10 unambiguous frames, 3 key changes, Pearson $r \ge 0.75$, `gain >= 2.0`, and at least 2 independent responses |
| **Sandbox & Safety** | `CTL_SRC_MAX` / `CTL_MAX_LINES` / `CTL_SLOW_S` | `3000` chars / `20000` lines / `0.12` s | Forbids `Import`, `While`, `ClassDef`, `With`, underscore attributes, and unsafe calls; line budget enforced via `sys.settrace` |
| **Lifecycle Guards** | `CTL_MAX_S` / `CTL_MAX_ERR` / `CTL_STILL` | `75.0` s / `3` errors / `8` ticks | Stops after 75 s without renewal, 3 consecutive errors, 8 consecutive ticks with fewer than `CTL_STILL_PX = 4` changed pixels (max RGB diff above `CTL_TOL`), scene change, refusal, or `DONE` |
| **Dispatch & Trace** | `CTL_RESEND_S` / `CTL_TRACE` | `1.0` s / `50` calls | Resends open `hold` every 1.0 s; protects timed commands while `el + 0.20 < commit_until - 0.05`; summarizes `s.find`/`s.moving`/`s.me` queries for Coach |

## 4. Experimental Results and Limitations

### 4.1. Cross-Version Experimental Comparison

Scores and runtime records taken from the repository root [README.md](../../README.md):

| Version | Core Architecture | Sample Solvers | Status / Startup | Public LB |
|---|---|---|---|---|
| v1 (`basic-baseline`) | Baseline Gemma 4 31B | 0 | 47s startup | `0.075` |
| v2 (`drex-v2`) | Drex Max + control prior + stuck-escape | 0 | 3m39s startup | `0.083` |
| v3 (`v3-gemma4-actor-coach`) | Gemma 4 31B + crop + multi-frame + coach | 0 | 62s startup | `0.113` |
| v4 (`v3-sglang-actor-coach`) | Qwen3.8-Flash-Next SGLang (no solvers) | 0 | 691s startup | `0.036` |
| **v5 (`v5-pure-ozertuu`)** | **Pure Generalist Qwen3.8 (Stateful Coach + AutoPILOT + Turn v2)** | **0** | **29s commit (BYOD CUDA)** | **`0.189`** |
| v6 (`v6-hybrid-looks-lab`) | Hybrid B20+ (`Looks` + `Lab`, `MAXREQ=4`) | 4 | 363s smoke OK | `0.389` |
| v6.1 (`v6-hybrid-looks-lab`) | v6 + pending-press + turn-scene guard | 4 | 29s commit, 8/8 tests | `0.410` |

Moving from **`0.036` (v4) to `0.189` (v5)** represents a **5.25x** improvement on the exact same Qwen3.8-Flash-Next model with zero sample solvers, while outperforming all three earlier Gemma/Drex generalist baselines (v1 `0.075`, v2 `0.083`, v3 `0.113`). Four direct codebase changes account for this gain:

1. **Correct input attribution and uninterrupted multi-step sequences**: Fixing the off-by-one lag via `run_entry`/`next_entry` gives both Coach and Actor accurate action feedback, while the dynamic commit window stops premature overwrites of movement and interaction sequences.
2. **Mode separation matched to game dynamics**: AutoPILOT at $5\,\mathrm{Hz}$ frees reflex-heavy games from $\sim 0.45\,\mathrm{s}$ VLM latency, while mouse-gated Turn Mode v2 protects turn-based puzzles from accidental clicks without slowing keyboard-driven games such as 2048.
3. **Stateful 64k Coach with `CHANGES` diff maps and `CoachConvo` prefix caching**: Reusing Mamba and KV prefixes on SGLang lets the Coach maintain continuous game memory across 10-minute episodes instead of re-deriving context per frame.
4. **Reliable startup infrastructure**: Combining the prebuilt SM120 cache with the verified BYOD CUDA image removes the startup fragility that degraded v4 (`691s` startup).

### 4.2. Remaining Bottlenecks in v5

Code inspection of v5 identifies four concrete limitations that motivated the subsequent v6, v6.1, and v7.0 iterations:

1. **Visual blind spots in `s.me()` and single-color `s.find()` within AutoPILOT**:
   - `CtlTracker.me_track()` detects the player only through linear correlation between the $4$ cardinal key directions (`_DIRS`) and scroll-subtracted screen displacement. Consequently, `s.me()` returns `None` in mouse-controlled games, rotational vehicle games, and camera-locked scrolling games (`self.follow == True`). Even when valid, requiring `CTL_ME_N = 10` frames and `CTL_ME_EV = 3` key transitions introduces noticeable identification warm-up delay.
   - `s.find((r, g, b), tol)` segments objects by an axis-aligned RGB cube around a single target color, which fails on multi-colored sprites, shaded lighting, or terrain matching the sprite hue. Likewise, `ctl_view()` preserves pixels farthest from one dominant background color, degrading on richly textured multi-layer backgrounds.
2. **Unablated cadence parameters (`PLAN_EVERY_S = 12.0`, `ACT_MAX_TOKENS = 64`, `COMMIT_MAX_S = 1.8`)**:
   - Shortening Coach refresh from `15.0` s to `12.0` s fires $2000$-token thinking passes more often, increasing contention on `MAXREQ = 2` against the Actor and hitting the `CONVO_TRIM_AT = 44000` reset threshold sooner (discarding prefix cache before the cut).
   - Raising `COMMIT_MAX_S` from `1.5` s to `1.8` s adds reaction lag in fast action games because early commit cancellation only triggers at `delta > 0.22`, whereas small projectiles or obstacles rarely alter $22\%$ of the frame.
   - Raising `ACT_MAX_TOKENS` to `64` permits needlessly long Actor outputs when a $15$ to $25$ token command suffices.
3. **Zero sample solvers on Public LB**:
   - Removing all $4$ hardcoded sample solvers yields an unconfounded generalist metric, but leaves Public LB roughly $0.18$ to $0.25$ points below hybrid systems (such as v6 `0.389` and v6.1 `0.410`) that exploit sample solvers on the $4$ public sample games. This gap applies strictly to Public LB and confers no sample-solver advantage on Private LB.
4. **Missing runtime edge guards**:
   - `Controller` lacks `pending-press` protection across consecutive tap/click transitions, and Turn Mode v2 lacks a `turn-scene guard` for scene transitions occurring while waiting for a turn. Both gaps were deferred and addressed starting in v6.1.
