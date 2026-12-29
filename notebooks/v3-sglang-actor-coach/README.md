# Version v4: Qwen3.8-Flash-Next SGLang Fast Actor and Async Coach

This document presents the architecture, inference serving setup, runtime behavior, and post-mortem analysis of **v4** (`notebooks/v3-sglang-actor-coach/gga-v3-sglang-actor-coach.ipynb`, Kaggle kernel `nguyendanglong0708/gga-v3-sglang-actor-coach`, submission v3, reference ID `60173457`). Although v4 cut median per-step latency by 3x compared to v3 Gemma 4 31B (`0.58s` vs `1.75s`), its score dropped sharply to **Public LB `0.036`** (down from `0.113` in v3). The post-mortem below separates directly measured evidence (`Observed`) from code-grounded hypotheses (`Inferred`) and traces how these findings led directly to the v5 design.

## 1. Problem Statement and Infrastructure Shift

In v3 (`v3-gemma4-actor-coach`, Public LB `0.113`), Gemma 4 31B running directly through `transformers` started quickly (`62s`), but per-step inference latency remained high (`1.75s` median, `4.60s` max, yielding only `14` turns in the `30s` smoke test). The Generalist Gaming Agent (GGA) environment runs in real time at $f_{\mathrm{game}} = 20\ \mathrm{FPS}$ ($\Delta_{\mathrm{frame}} = 50\ \mathrm{ms}$) and never pauses while the agent thinks. A `1.75s` reply therefore skips roughly `35` frames between consecutive actions, and every Mini-Coach call in v3 directly blocked the main control loop.

Version v4 aimed to remove both bottlenecks while staying purely generalist (zero hardcoded solvers for sample games):

1. **Faster MoE model and offline serving stack**: Replace synchronous Gemma 4 31B with `Qwen3.8-Flash-Next` (125B total MoE parameters, 6B active per token, W4A16 AutoRound quantization) paired with an MTP speculative drafter (`albucino`), served via Pennyroyal SGLang v2.5.3 on an `NVIDIA RTX PRO 6000 Blackwell Server Edition` GPU (SM120 architecture, `94.17 GB` usable VRAM).
2. **Decoupled asynchronous dual-stream execution**: Configure two concurrent request slots (`max_running_requests = 2`) and RadixAttention prefix caching to run a low-latency reflex loop (System 1: Fast Actor, `enable_thinking=False`) concurrently with a non-blocking background planner (System 2: Async Thinking Coach, `enable_thinking=True`).

Because the Pennyroyal wheelhouse is compiled for CPython 3.12 (`cp312`) while Kaggle notebooks default to Python 3.13, v4 isolates the SGLang server inside a dedicated virtual environment (`/tmp/sgl-intel/venv` using `/usr/bin/python3.12`) and unpacks the prebuilt SM120 compilation cache from `ozertuu/gga-0-397-sglang-cache-builder` (`sgl-intel-prebuilt.tar.gz`). The Python 3.13 notebook process communicates with the server over local HTTP at `http://127.0.0.1:8001/v1/chat/completions`.

## 2. Formalization and Dual-Stream Architecture

### 2.1. Visual Preprocessing: Automatic Cropping and Coordinate Mapping

At step $t$, the raw screenshot is an RGB tensor $I_t \in \{0, \dots, 255\}^{H \times W \times 3}$. The function `detect_game_bbox` estimates solid letterbox or pillarbox border color as the per-channel median of the four corner pixels:

$$
\mathbf{b}_t = \operatorname{median}\big(I_t(0, 0),\, I_t(0, W - 1),\, I_t(H - 1, 0),\, I_t(H - 1, W - 1)\big) \in \mathbb{R}^3.
$$

The per-pixel $L_\infty$ color deviation from the estimated border is:

$$
D_t(y, x) = \max_{c \in \{R, G, B\}} \lvert I_t(y, x, c) - b_{t, c} \rvert.
$$

Active row and column index sets $\mathcal{Y}_t$ and $\mathcal{X}_t$ are selected with deviation threshold $\tau_d = 14$ and active-pixel density threshold $\rho = 0.02$:

$$
\mathcal{Y}_t = \left\{y : \frac{1}{W}\sum_{x=0}^{W-1} \mathbb{I}[D_t(y, x) > 14] > 0.02\right\}, \qquad \mathcal{X}_t = \left\{x : \frac{1}{H}\sum_{y=0}^{H-1} \mathbb{I}[D_t(y, x) > 14] > 0.02\right\}.
$$

The candidate crop box $B_t = (x_0, y_0, x_1, y_1) = (\min \mathcal{X}_t,\, \min \mathcal{Y}_t,\, \max \mathcal{X}_t + 1,\, \max \mathcal{Y}_t + 1)$ is accepted only when $x_1 - x_0 \ge 0.35 W$, $y_1 - y_0 \ge 0.35 H$, and it does not simultaneously satisfy $x_1 - x_0 > 0.98 W$ and $y_1 - y_0 > 0.98 H$; otherwise the agent keeps the full frame $(0, 0, W, H)$. The crop box $B_t$ is recomputed when $t \le 3$, periodically at $t \equiv 0 \pmod{25}$, or upon a major scene transition ($\mathrm{MAD}_t > 28.0$).

Before JPEG encoding, `add_grid_overlay` draws yellow `(255, 255, 0)` ruler ticks at normalized positions `200`, `400`, `600`, and `800` along all four edges of the cropped frame. When the model predicts normalized coordinates $(u, v) \in [0, 999]^2$, `_norm_to_px` maps them back to full-viewport pixels:

$$
p_x = \operatorname{clip}\!\left(x_0 + \operatorname{round}\!\left(\frac{\operatorname{clip}(u, 0, 999) \cdot \max(1, x_1 - x_0 - 1)}{999}\right),\, 0,\, W - 1\right),
$$

$$
p_y = \operatorname{clip}\!\left(y_0 + \operatorname{round}\!\left(\frac{\operatorname{clip}(v, 0, 999) \cdot \max(1, y_1 - y_0 - 1)}{999}\right),\, 0,\, H - 1\right).
$$

### 2.2. Real-Time Mode Detection and Multi-Frame Input Construction

The cropped image $C_t = \operatorname{crop}(I_t, B_t)$ is bilinearly downsampled to a $64 \times 64$ grayscale signature $S_t \in \mathbb{R}^{64 \times 64}$ via `frame_signature`. The mean absolute difference between consecutive steps is:

$$
\mathrm{MAD}_t = \frac{1}{4096} \sum_{i=1}^{64}\sum_{j=1}^{64} \lvert S_t(i, j) - S_{t-1}(i, j) \rvert.
$$

A binary motion flag $m_t = \mathbb{I}[\mathrm{MAD}_t \ge 1.6]$ is appended to a sliding window $\mathcal{W}_t$ of maximum length $10$, and the consecutive stuck counter updates as $s_t = (s_{t-1} + 1)(1 - m_t)$. The real-time indicator $r_t \in \{0, 1\}$ and the visual input list $\mathcal{V}_t$ sent to Fast Actor are defined by:

$$
r_t = \mathbb{I}\!\left[\lvert\mathcal{W}_t\rvert \ge 4 \;\land\; \frac{1}{\lvert\mathcal{W}_t\rvert}\sum_{m \in \mathcal{W}_t} m \ge 0.35\right],
$$

$$
\mathcal{V}_t = \begin{cases}
\big[\operatorname{Enc}_{512, 80, \mathrm{off}}(C_{t-1}),\; \operatorname{Enc}_{576, 85, \mathrm{on}}(C_t)\big], & \text{if } r_t = 1 \text{ and } C_{t-1} \neq \varnothing, \\
\big[\operatorname{Enc}_{704, 88, \mathrm{on}}(C_t)\big], & \text{otherwise},
\end{cases}
$$

where $\operatorname{Enc}_{d, q, g}$ denotes JPEG encoding (`encode_jpeg_data_url`) with maximum side length $d$ pixels, quality $q$, and edge-ruler flag $g \in \{\mathrm{on}, \mathrm{off}\}$.

### 2.3. Latency Budget, Game Cadence, and Dual-Stream Coordination

Let $L_{\mathrm{actor}}(t)$ denote the wall-clock duration of `Agent.step` at turn $t$. Because the simulator advances continuously during inference, the effective decision rate $f_{\mathrm{act}}$ and elapsed frame gap $\Delta F_t$ between actions satisfy:

$$
f_{\mathrm{act}} \approx \frac{1}{\operatorname{median}_t L_{\mathrm{actor}}(t)}, \qquad \Delta F_t \approx \left\lfloor f_{\mathrm{game}} \cdot L_{\mathrm{actor}}(t) \right\rfloor.
$$

With v4 measuring $\operatorname{median}(L_{\mathrm{actor}}) = 0.58\ \mathrm{s}$ (max $1.75\ \mathrm{s}$), control frequency reached $f_{\mathrm{act}} \approx 1.72\ \mathrm{Hz}$ ($\Delta F \approx 11.6$ frames), up from $0.57\ \mathrm{Hz}$ ($\Delta F \approx 35$ frames) in v3.

In the background, Async Thinking Coach spawns on a daemon thread only when `coach_busy = False`, `server_ready = True`, and the trigger predicate holds:

$$
\mathrm{Trigger}(t) \iff \big(t_{\mathrm{coach}} = 0 \land t \ge 2\big) \;\lor\; \big(\Delta t_{\mathrm{coach}} \ge 14.0\ \mathrm{s}\big) \;\lor\; \big(\Delta t_{\mathrm{coach}} \ge 5.0\ \mathrm{s} \land (s_t \ge 3 \lor \mathrm{MAD}_t > 28.0)\big),
$$

where $\Delta t_{\mathrm{coach}} = t_{\mathrm{now}} - t_{\mathrm{coach}}$ is the elapsed wall time since the previous Coach launch. To block stale replies from leaking across game boundaries, a monotonic generation counter $g$ (`game_gen`, guarded by `threading.Lock`) increments whenever `elapsed_s < last_elapsed` or a new game begins; the Coach thread commits `strategy_card` only if $g_{\mathrm{worker}} = g_{\mathrm{current}}$. However, v4 enforces no intra-game staleness TTL and provides no isolated GPU queue separating Coach and Actor requests.

```mermaid
sequenceDiagram
    participant Env as "GGA Env (20 FPS)"
    participant Agent as "Agent.step (Lock + game_gen)"
    participant Coach as "Async Coach Thread"
    participant SGL as "SGLang Server (MAXREQ=2)"

    Env->>Agent: "obs (frame, info, held, last_action)"
    Agent->>Agent: "Auto-crop B_t, 64x64 MAD_t, mode r_t"
    alt "Trigger(t) true and coach_busy false"
        Agent->>Coach: "Spawn worker (gen=g, <=3 crops, 6 logs)"
        Coach->>SGL: "POST chat (thinking=True, max_tokens=1100, T=0.4)"
    end
    Agent->>SGL: "POST chat (thinking=False, max_tokens=128, V_t, card)"
    SGL->>Agent: "Single-line JSON action"
    Agent->>Agent: "parse_and_validate_action (fallback skip)"
    Agent->>Env: "Action (sequence, click, hold_keys, skip)"
    SGL->>Coach: "5-line Strategy Card (or reasoning fallback)"
    Coach->>Agent: "Commit strategy_card if gen == game_gen"
```

## 3. SGLang Serving and Agent Implementation Details

### 3.1. SGLang Serving Configuration

All server parameters below are extracted directly from the `CFG` dictionary, `_prepare_flashnext` (Cell 3), and `serve.log`:

| Config Group | Parameter / `CFG` Key | Deployed Value | Technical Role |
|---|---|---|---|
| Target model | `model_path` | `intel-qwen3.8-flash-next-w4a16-autoround` | Qwen3.8-Flash-Next 125B MoE (6B active), 38 safetensors shards, AutoRound INT4 (`bits=4`), `dtype=bfloat16`, `ple_offload_embedding` enabled. |
| MTP drafter | `speculative_draft_model_path` | `albucino-qwen3-8-flash-next-drafter` (draft view) | Symmetric compressed-tensors INT4 (`group_size=32`), 2 symlinked shards prepared by `prepare_draft_view`, regex rewrite targeting `mtp.layers.0.mlp.experts`. |
| Speculation & FR-Spec | `SPEC`, `SPEC_STEPS`, `FRSPEC` | `NEXTN` (`EAGLE`), 3 steps, `topk=1`, 4 draft tokens, `hot_tokens_64k.pt` | Accelerates decoding with `speculative_accept_threshold_single=1.0`, `acc=1.0`, `gdn_mtp_cache_mode=none`, and SHA-256 verification of token map and tokenizer. |
| Memory & KV cache | `CTX`, `MEMFRAC`, `KVDTYPE` | `32768`, `0.92`, `fp8_e4m3` | Maintains a 32k context window for Actor and Coach; FP8 E4M3 KV cache applies to both target and draft models. |
| Mamba / linear attention | `MAMBA_CACHE`, `SSM_DTYPE`, `MAMBA_RADIX`, `LINEAR_BACKEND` | `16` slots, `bfloat16`, `extra_buffer`, `flashinfer` | Allocates 8 Mamba slots per request, `mamba_track_interval=64`, FlashInfer backend for linear prefill/decode and attention. |
| Concurrency & CUDA graphs | `MAXREQ`, `CUDAGRAPH_MAXBS`, `CHUNK`, `MAX_PREFILL` | `2`, `[1, 2]`, `8192`, `16384` | Up to 2 concurrent requests (Actor + Coach), `page_size=64`, `lpm` scheduling policy, prefill CUDA graphs disabled for multimodal serving. |
| Multimodal & SM120 flags | `mm_feature_transport`, `image_processor_backend`, SM120 env | `cpu`, `pil`, `TORCH_CUDA_ARCH_LIST=12.0` | Runs image preprocessing on CPU, enables `SGLANG_ENABLE_SM120_LOWM_BF16_GEMM=1`, disables experimental SM120 FP8 paths. |
| Weight loading & precache | `PREFETCH_CHECKPOINTS`, `DROP_CACHE_AFTER_LOAD`, `precache` | `True`, `True`, `threads=16` (wheels) / `threads=8` (weights) | Sequential 32 MiB (`32 * 1024 * 1024` bytes) reads, 1-shard lookahead (max 4 reader threads), `enable_multithread_load=false`. |
| Parsers & chat template | `reasoning_parser`, `tool_call_parser`, `default_chat_template_kwargs` | `qwen3`, `qwen3_coder`, `{"preserve_thinking": true}` | Uses checkpoint `chat_template.jinja`, `warmups=structured_output`, `watchdog_timeout=1800`. |

### 3.2. Agent Hyperparameters and Safeguards

The dual-stream agent settings in Cell 5 are summarized below:

| Component | Parameter | Value | Behavioral Notes |
|---|---|---|---|
| System 1 (Fast Actor) | `enable_thinking`, `max_tokens`, `temperature`, `stop` | `False`, `128`, `0.0` (`0.35` when $s_t \ge 3$), `None` | Emits one single-line JSON action (`click`, `move`, `drag`, `scroll`, `press_key`, `hold_keys`, `sequence`, `wait`, `skip`). Timeout is `30.0s` for the first 2 calls and `15.0s` thereafter. |
| System 2 (Async Coach) | `enable_thinking`, `max_tokens`, `temperature`, `timeout` | `True`, `1100`, `0.4`, `35.0s` | Receives up to 3 recent frames (`max_side=512`, `quality=80`, grid overlay on the last frame only) and 6 recent log lines; returns a strategy card capped at 8 lines (truncated to 700 chars). |
| Startup budget | `SERVE_AT_S`, `COMMIT_WAIT_S` | `810s` (`13.5` min), `1680s` (`28.0` min) | Competition rerun imposes a hard `900s` (`15` min) startup cap. If `SERVE_AT_S` expires on rerun, the notebook still launches `GGAInferenceServer`. |
| Stuck & drag guards | `stuck_steps`, `prog_left`, `_fallback_probe` | $s_t \ge 2$ (warning), $s_t \ge 8$ and $s_t \equiv 2 \pmod{3}$ (probe), `drag` with `prog_left > 0.15` | Only `drag` is protected by returning `Action('skip')`. The fallback probe cycles through 4 fixed actions: center click, `Enter`, `Space`, and click at `(cx, y0 + 0.65 * ch)`. |
| Action validation | `parse_and_validate_action` | Key normalization via `gga.protocol.normalize_key` | Caps `sequence` length at $\min(12, N_{\max})$ (`MAX_STEPS`); any JSON parse failure, invalid key, or empty step list silently degrades to `Action('skip')`. |

## 4. Experimental Results and Failure Post-Mortem

### 4.1. Observed Experimental Evidence (`Observed`)

The table below compares v4 across its two failed startup-timeout drafts (`data/v3_logs/`, `data/v3_v2_logs/`) and its official submission (commits `eb16fc9`, `2f71d6f`, `1792afa`) against adjacent versions in the same repository:

| Version / Run | Model & Serving Stack | Startup Time | Smoke Test (`asteroid_capitalist`, `30s`) | Public LB |
|---|---|---|---|---|
| v1 (`basic-baseline`) | Gemma 4 31B (`transformers`) | `47s` | `31` turns, median `0.82s`, `0` refused | `0.075` |
| v2 (`drex-v2`) | Drex Max 255-way | `219s` | `23` turns, median `1.02s`, `0` refused | `0.083` |
| v3 (`v3-gemma4-actor-coach`) | Gemma 4 31B + Crop + Multi-frame + Mini-Coach | `62s` | `14` turns, median `1.75s` (max `4.60s`), `coach_calls=1`, `0` refused | `0.113` |
| v4 draft 1 (`data/v3_logs`) | Qwen3.8 SGLang (`SERVE_AT_S=780s`, 3-thread precache after unpack) | `>781.5s` (`ready=False`, `16/38` shards) | `149` turns, median `0.01s`, `_fallback_probe` only, `coach_updates=0` | Not submitted |
| v4 draft 2 (`data/v3_v2_logs`) | Qwen3.8 SGLang (`SERVE_AT_S=780s`, 8-thread precache before unpack, `185.40 GB` in `342.99s`) | `>781.7s` (`ready=False`, `23/38` shards) | `147` turns, median `0.01s`, `_fallback_probe` only, `coach_updates=0` | Not submitted |
| **v4 official (`ref 60173457`)** | **Qwen3.8-Flash-Next SGLang + MTP + Fast Actor + Async Coach** | **`691.2s`** (`~11.52` min) | **`35` turns, `actor_calls=35`, `coach_updates=2`, median `0.58s` (max `1.75s`), `0` refused** | **`0.036`** |
| v5 (`v5-pure-ozertuu`) | Pure Generalist Qwen3.8 (`StartStep`, stateful 64k Coach, commit window, 5 Hz controller) | `29s` commit (SM120 cache tuned for rerun) | Same `Qwen3.8-Flash-Next` model family | `0.189` |

A key observation from `data/v3_v2_logs/serve.log` is non-uniform safetensors loading throughput: shards 1 through 16 loaded in `15s` to `22s` each, whereas shards 17 through 23 slowed down sharply to `30.1s` to `51.54s` per shard. This drop indicates disk I/O contention and OS page-cache thrashing when the 8-thread `precache` job reads `185.40 GB` concurrently with SGLang running `weight_loader_drop_cache_after_load=True`.

### 4.2. Root-Cause Diagnosis: `Observed` vs `Inferred`

The regression from `0.113` (v3) to `0.036` (v4) despite cutting median latency from `1.75s` to `0.58s` stems from seven compounding design flaws and code defects verifiable in the notebook:

1. **Startup-budget cliff and a latent `NameError` in `wait_for_flash`**:
   - *Observed*: Commit-run startup took `691.2s`, leaving only `118.8s` of margin before `SERVE_AT_S = 810s` (and `208.8s` before the hard `900s` limit). On the exact same GPU hardware, two prior runs stalled at `16/38` and `23/38` shards at the `780s` cutoff due to I/O variance. In addition, the standalone function `wait_for_flash` (Cell 5) references `self.err_prints` inside its `except Exception as exc:` handler even though it is not a method of `Agent`; if `serve.log` does not yet exist on the first tail read, Python raises a `NameError` that aborts the startup wait loop.
   - *Inferred*: On Kaggle's hidden evaluation reruns with cold storage and variable disk bandwidth, SGLang can easily exceed `810s`, forcing early games (or the entire evaluation run) into blind `_fallback_probe` execution and collapsing the aggregate score toward zero.

2. **Missing title-screen handler (`StartStep`) and animation-defeated stuck detection**:
   - *Observed*: v4 has no dedicated menu-exit phase before handing control to the VLM. Menu navigation relies entirely on the non-thinking Fast Actor (`enable_thinking=False`), and `_fallback_probe` triggers only when `stuck_steps >= 8` (and then only once every 3 turns). However, `stuck_steps` resets to `0` whenever $\mathrm{MAD}_t \ge 1.6$.
   - *Inferred*: In games with animated title screens (scrolling backgrounds, blinking Start buttons, background attract demos), $\mathrm{MAD}_t$ stays above `1.6` continuously, so the stuck counter never increments and neither stuck warnings nor menu-exit probes ever fire.

3. **Self-cancellation of action sequences due to missing program commit window**:
   - *Observed*: `ACTOR_SYSTEM` instructs the model to emit `sequence` commands with 1 to 3 steps lasting `150` to `400 ms` each (up to `1.2s` total). Yet `Agent.step` checks `prog_left > 0.15` solely when `self.last_tool == 'drag'`, leaving `sequence` and `hold_keys` unprotected.
   - *Inferred*: Fast inference (`0.58s` median) actually amplifies this bug: before a `0.8s` to `1.2s` `sequence` finishes its second or third step, the next turn overwrites it, repeatedly interrupting held inputs and causing the avatar to jitter in place.

4. **Off-by-one input attribution and missing multi-turn prefix reuse**:
   - *Observed*: `recent_log` attributes frame delta $\mathrm{MAD}_t$ measured at step $t$ directly to `self.last_action` from step $t - 1$. When the `drag` guard exits early with `Action('skip')`, `self.last_action` is not updated to `'skip'`, so the next frame change is misattributed to the stale `drag`. Furthermore, `SGLangClient.chat` places images before text in a single stateless `user` message with no multi-turn history, preventing RadixAttention from reusing prefixes beyond `ACTOR_SYSTEM`.
   - *Inferred*: In real-time games, most of $\mathrm{MAD}_t$ comes from autonomous world motion rather than the agent's latest keypress. Logging `CHANGED(mad=...)` injects false-positive feedback for ineffective keys and skews both Actor and Coach decisions.

5. **Low-resolution dual-frame noise and mid-game crop drift**:
   - *Observed*: Once the 10-step motion window has at least 35% active frames ($\mathrm{MAD}_t \ge 1.6$), `REAL-TIME` mode shrinks the current frame's max side from `704 px` to `576 px` to make room for the previous frame (`512 px`), doubling visual prefill tokens. Meanwhile, `detect_game_bbox` uses a 4-corner median with `diff > 14`, which can clip dark playfield edges (observed as `bbox=(0, 14, 1600, 878)` during smoke testing) and re-runs every 25 turns or whenever $\mathrm{MAD}_t > 28.0$.
   - *Inferred*: Downscaling to `576 px` while painting yellow ruler ticks over HUD edges degrades recognition of small text, projectiles, and buttons; mid-game `bbox` shifts also invalidate the `0` to `999` normalized coordinates stored in the Coach's Strategy Card.

6. **Stateless Coach, reasoning leakage, and GPU contention under `MAXREQ=2`**:
   - *Observed*: The Coach holds no persistent conversation state and receives only the prior 700-char card plus 3 frames. If thinking hits `max_tokens=1100` before closing `<think>`, `content` is empty and `SGLangClient.chat` falls back to `out = msg.get('reasoning_content')`, truncating the first 8 lines (700 chars) of unfinished reasoning straight into `strategy_card`. At the same time, co-scheduling a 3-image Coach call alongside Fast Actor under `MAXREQ=2` drives Actor peak latency up to `1.75s`.
   - *Observed + Inferred on `0 refused`*: Reporting `refused=0` in the `30s` smoke test is misleading because `parse_and_validate_action` silently converts malformed JSON, unrecognized key names, or empty arrays into `Action('skip')`, which the evaluation runner accepts with `ok=True`. With server-wide `preserve_thinking=True` enabled and no constrained decoding on Fast Actor, unseen games can suffer high silent `skip` rates without incrementing `refused`.

7. **Absence of Turn Mode handling and high-frequency closed-loop control**:
   - *Observed*: Despite tracking `is_realtime`, v4 implements no screen-settle wait for turn-based animations, no mouse guard in turn-based play, and no local Python closed-loop controller (5 Hz) between VLM calls.
   - *Inferred*: In puzzle and turn-based strategy games, firing a new command every `0.58s` before prior animations settle risks double-clicking or acting on stale board states.

### 4.3. Takeaways and Direct Motivation for v5

The `0.036` outcome establishes a clear engineering lesson: **fast MoE inference only converts into leaderboard score when paired with execution discipline, reliable startup headroom, and stateful strategic context**. Every failure mode diagnosed above directly drove the architecture of v5 (`v5-pure-ozertuu`, **Public LB `0.189`**, a >5.2x jump on the same `Qwen3.8-Flash-Next` model):

1. Add a dedicated `StartStepAgent` to clear title screens and menus cleanly before handing off to the VLM.
2. Replace the stateless Coach with a stateful multi-turn Thinking Coach (64k context) featuring staleness filtering (discarding replies older than `12s` of game time) and clean separation of reasoning from output cards.
3. Switch Fast Actor to a single high-resolution frame, enforce a `1.5s` program commit window so multi-step actions finish uninterrupted, and fix off-by-one input attribution.
4. Integrate a 5 Hz Python closed-loop controller alongside explicit Turn Mode handling and streamline SGLang startup to roughly `6.5` minutes.
