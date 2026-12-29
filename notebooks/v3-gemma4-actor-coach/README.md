# Version v3: Gemma 4 31B Actor and Scheduled Mini-Coach

## 1. Problem Statement and Design Motivation

In the Generalist Gaming Agent (GGA) benchmark, an agent controls unseen browser games running at 20 FPS in a non-pausing environment while the model runs inference. Two prior iterations exposed core bottlenecks of applying a Vision-Language Model (VLM) directly:

1. **Limitations of v1 (`0.075` Public LB, `47s` startup)**: Runs `gemma-4-31b-it-qat-w4a16-ct` as a baseline on a single raw frame per turn. The agent lacks temporal velocity cues, suffers aiming drift when solid letterbox or pillarbox borders occupy part of the frame, and stalls between replies because it does not emit multi-step `sequence` action programs.
2. **Limitations of v2 (`0.083` Public LB, `3m39s` startup)**: Adds control priors and a stuck-escape mechanism, raising the leaderboard score slightly over v1, but still lacks past-frame context for motion estimation and incurs a much longer startup time.

Version **v3** ([gga-v3-gemma4-actor-coach.ipynb](gga-v3-gemma4-actor-coach.ipynb), configured in [kernel-metadata.json](kernel-metadata.json)) preserves the `gemma-4-31b-it-qat-w4a16-ct` checkpoint and the parallel weight preloading strategy from v1, while redesigning the perception and decision loop around five engineering objectives:

- Remove static background margins through automatic game-area cropping (Auto-Crop) paired with a normalized `[0, 999]` coordinate ruler overlay to improve clicking and aiming precision.
- Classify real-time versus turn-based or static games automatically from frame differences, sending a `[PREV, NOW]` image pair for real-time games and a sharper single `704px` frame for static screens.
- Enforce compact single-line JSON output via a forced JSON prefix, Prompt Lookup Decoding, and full validation across all 11 tools, prioritizing `sequence` programs to keep inputs active across inter-turn inference latency.
- Introduce a periodic strategic planner (**Scheduled Mini-Coach**) that runs sequentially on the same GPU to avoid CUDA stream contention and maintains a concise 4-line Strategy Card.
- Track an Action-Effect Memory paired with tiered stuck-escape (prompt warnings, mild temperature sampling, and deterministic menu probes).

## 2. Mathematical Formulation and Architecture

### 2.1. Per-Turn Execution Pipeline

Each call to `Agent.step(obs, tools)` executes sequentially from visual preprocessing, drag protection and severe-stall gating, and scheduled strategic updates to actor inference and parameter validation.

```mermaid
flowchart LR
    Obs["RGB observation and metadata"] --> Pre["Auto-Crop bbox and 64x64 MAD"]
    Pre --> Gate{"Active drag guard or severe stall?"}
    Gate -->|"Yes"| Bypass["Return skip or cyclic probe"]
    Gate -->|"No"| CoachGate{"Mini-Coach due?"}
    CoachGate -->|"Yes (synchronous)"| Coach["Mini-Coach 512px (max 88 tokens)"]
    Coach --> Mode["Pack frame payload and Strategy Card"]
    CoachGate -->|"No"| Mode
    Mode --> Actor["Actor Gemma 4 31B (JSON, max 84 tokens)"]
    Actor --> Val["Validate 11 tools and map coordinates"]
    Val --> Exec["Execute action (20 FPS)"]
    Bypass --> Exec
```

### 2.2. Automatic Game-Area Detection and Affine Coordinate Mapping

Let $I \in \{0, \dots, 255\}^{H \times W \times 3}$ denote the full RGB frame stored as `int16`. If $W < 64$ or $H < 64$, the bounding box remains the full frame $B = (0, 0, W, H)$. Otherwise, `detect_game_bbox` estimates the background color $\mathbf{b} \in \mathbb{R}^3$ as the per-channel median across the four corner pixels:

$$
\mathcal{C} = \{I(0, 0),\, I(0, W - 1),\, I(H - 1, 0),\, I(H - 1, W - 1)\}, \qquad \mathbf{b} = \operatorname{median}(\mathcal{C})
$$

The color deviation at pixel $(y, x)$ is computed under the $L_\infty$ norm across the three RGB channels:

$$
D(y, x) = \max_{c \in \{R, G, B\}} \left| I_c(y, x) - b_c \right|
$$

A row $y$ or column $x$ is marked active if the fraction of pixels exceeding the background threshold $\tau_{\mathrm{bg}} = 14$ is strictly greater than $\rho_{\mathrm{act}} = 0.02$:

$$
r(y) = \mathbb{I}\!\left(\frac{1}{W} \sum_{x=0}^{W-1} \mathbb{I}(D(y, x) > 14) > 0.02\right), \qquad c(x) = \mathbb{I}\!\left(\frac{1}{H} \sum_{y=0}^{H-1} \mathbb{I}(D(y, x) > 14) > 0.02\right)
$$

Define $\mathcal{X} = \{x : c(x) = 1\}$ and $\mathcal{Y} = \{y : r(y) = 1\}$. When both sets are non-empty, the candidate half-open bounding box is $B_{\mathrm{cand}} = (x_0, y_0, x_1, y_1)$ with:

$$
x_0 = \min \mathcal{X}, \quad x_1 = \max \mathcal{X} + 1, \quad y_0 = \min \mathcal{Y}, \quad y_1 = \max \mathcal{Y} + 1
$$

To guard against over-cropping narrow artifacts or trimming negligible borders, $B_{\mathrm{cand}}$ is accepted only when it satisfies both the minimum span constraint and the non-trivial border constraint:

$$
B = \begin{cases}
(0, 0, W, H), & \text{if } (x_1 - x_0) < \lfloor 0.35 W \rfloor \lor (y_1 - y_0) < \lfloor 0.35 H \rfloor \\
(0, 0, W, H), & \text{if } (x_1 - x_0) > \lfloor 0.98 W \rfloor \land (y_1 - y_0) > \lfloor 0.98 H \rfloor \\
(x_0, y_0, x_1, y_1), & \text{otherwise}
\end{cases}
$$

The bounding box $B$ is recomputed on the first three turns ($t \le 3$), periodically every 25 turns ($t \bmod 25 = 0$), and immediately whenever a major scene transition occurs ($\mathrm{MAD}_t > 28.0$). On the cropped and resized image, `add_grid_overlay` draws 9-pixel yellow `RGB(255, 255, 0)` ruler ticks along all four edges at fractional positions $f \in \{0.2, 0.4, 0.6, 0.8\}$ with labels `200`, `400`, `600`, and `800`.

When the Actor outputs normalized coordinates $(n_x, n_y)$ on the $[0, 999]^2$ grid, `_norm_to_px` rounds and clamps each coordinate (defaulting to $500$ on parse failure) and applies an affine mapping back to full-frame pixels $[x_0, x_1 - 1] \times [y_0, y_1 - 1] \subseteq [0, W - 1] \times [0, H - 1]$:

$$
\hat{n}_x = \operatorname{clip}(\operatorname{round}(n_x), 0, 999), \qquad \hat{n}_y = \operatorname{clip}(\operatorname{round}(n_y), 0, 999)
$$

$$
c_w = \max(1,\, x_1 - x_0 - 1), \qquad c_h = \max(1,\, y_1 - y_0 - 1)
$$

$$
p_x = \operatorname{clip}\!\left(x_0 + \operatorname{round}\!\left(\frac{\hat{n}_x \cdot c_w}{999}\right),\, 0,\, W - 1\right), \qquad p_y = \operatorname{clip}\!\left(y_0 + \operatorname{round}\!\left(\frac{\hat{n}_y \cdot c_h}{999}\right),\, 0,\, H - 1\right)
$$

### 2.3. Frame Differencing, Mode Classification, and Stall Detection

The cropped frame $I_t^{\mathrm{crop}}$ is resized bilinearly to a $64 \times 64$ grayscale signature $S_t \in [0, 255]^{64 \times 64}$ (`float32`). On turn $t = 1$, the difference defaults to $\mathrm{MAD}_1 = 99.0$. For $t \ge 2$, the mean absolute difference between consecutive signatures is:

$$
\mathrm{MAD}_t = \frac{1}{64^2} \sum_{i=1}^{64} \sum_{j=1}^{64} \left| S_t(i, j) - S_{t-1}(i, j) \right|
$$

From $\mathrm{MAD}_t$, the agent updates the stall counter $k_{\mathrm{stuck}, t}$ (`stuck_steps`), the major scene shift flag $s_{\mathrm{shift}, t}$ (`major_shift`), and the binary motion indicator $m_t$ appended to the sliding window $\mathcal{M}_t$ (`motion_window`, maximum length $L_m = 10$):

$$
m_t = \mathbb{I}(\mathrm{MAD}_t \ge 1.6), \qquad k_{\mathrm{stuck}, t} = \begin{cases}
k_{\mathrm{stuck}, t-1} + 1, & \text{if } \mathrm{MAD}_t < 1.6 \\
0, & \text{if } \mathrm{MAD}_t \ge 1.6
\end{cases}
$$

$$
s_{\mathrm{shift}, t} = \mathbb{I}(\mathrm{MAD}_t > 28.0)
$$

Real-time mode $r_t$ (`is_realtime`) is inferred from the proportion of moving frames inside $\mathcal{M}_t$:

$$
r_t = \mathbb{I}\!\left(\lvert \mathcal{M}_t \rvert \ge 4 \;\land\; \frac{1}{\lvert \mathcal{M}_t \rvert} \sum_{m \in \mathcal{M}_t} m \ge 0.35\right)
$$

Let $\Phi(I, s, g)$ denote `prep_frame`, which resizes image $I$ to maximum side $s$ and draws the coordinate ruler overlay when $g = 1$. Let $u_t \in \{0, 1\}$ denote the multi-image safety flag `multi_image_ok`. The visual input list $\mathcal{V}_t$ passed to the Actor follows:

$$
\mathcal{V}_t = \begin{cases}
\left[\,\Phi(I_{t-1}^{\mathrm{crop}},\, 384,\, 0),\; \Phi(I_t^{\mathrm{crop}},\, 576,\, 1)\,\right], & \text{if } u_t = 1 \land I_{t-1}^{\mathrm{crop}} \neq \emptyset \land r_t = 1 \\
\left[\,\Phi(I_t^{\mathrm{crop}},\, 576,\, 1)\,\right], & \text{if } r_t = 1 \text{ and the multi-image guard fails} \\
\left[\,\Phi(I_t^{\mathrm{crop}},\, 704,\, 1)\,\right], & \text{if } r_t = 0
\end{cases}
$$

If a 2-image generation call raises an exception, the agent permanently sets `multi_image_ok = False` and retries immediately on the current frame `[images[-1]]`.

### 2.4. Drag Protection, Sequence Programs, and Tiered Stuck-Escape

Before invoking the VLM, two fast-path guards run in priority order:

1. **Active `drag` protection**: If the previous tool was `drag`, remaining program time satisfies `program_left_s > 0.15`, and $k_{\mathrm{stuck}, t} = 0$, the agent immediately returns `Action('skip')` so the ongoing drag gesture is not cancelled mid-flight.
2. **Severe stall probe**: When $k_{\mathrm{stuck}, t} \ge 8$ and $k_{\mathrm{stuck}, t} \equiv 2 \pmod{3}$ (that is, $k_{\mathrm{stuck}, t} \in \{8, 11, 14, \dots\}$), the agent bypasses both the Mini-Coach and the Actor to emit a 4-action deterministic cycle indexed by `probe_idx % 4`: click the crop center $(c_x, c_y)$, press `Enter` (`120 ms`), press `Space` (`120 ms`), and click the lower-center region $(c_x, \lfloor y_0 + 0.65 (y_1 - y_0) \rfloor)$.

For milder stalls, two interventions modify Actor inference:

- When $k_{\mathrm{stuck}, t} \ge 2$: append `WARNING: Screen UNCHANGED for k turns! Do NOT repeat last action.` to the prompt alongside the last 4 entries of `recent_log` (tagged `REFUSED`, `NO_CHANGE`, or `CHANGED`).
- When $k_{\mathrm{stuck}, t} \ge 3$: switch decoding from greedy (`T = 0.0`, `prompt_lookup_num_tokens=20`) to mild sampling (`T = 0.45`, `top_p=0.9`).

For the `sequence` tool, `parse_and_validate_action` compiles a step program $P = (s_1, \dots, s_M)$ with $1 \le M \le \min(12, M_{\max})$, where $M_{\max}$ is `MAX_STEPS`. Each step $s_j$ is a complete input state snapshot containing validated keys (at most `MAX_KEYS`), validated mouse buttons in `BUTTONS`, affine pointer coordinates $(p_x, p_y)$ (included only when both `x` and `y` are present and non-null), and duration $d_j$ specified as `duration_frames` in $[0, 200]$ (when `duration_frames` is provided without `duration_ms`) or `duration_ms` in $[0, D_{\max}]$ (`MAX_HOLD_MS`, default `0`). By prompt convention, the final step sets $d_M = 0$ so held keys and buttons persist while the model computes the next turn.

### 2.5. Scheduled Mini-Coach Cadence

To preserve memory safety and avoid CUDA stream contention on a single GPU, the Mini-Coach shares the `model` instance with the Actor and executes sequentially right before Actor inference whenever the trigger predicate $\mathrm{due}_t$ holds. With $\Delta t_{\mathrm{coach}} = t - t_{\mathrm{coach}}$ (where `last_coach_turn` is initialized to $t_{\mathrm{coach}} = 0$ at the start of each game):

$$
\mathrm{due}_t = (t = 2) \;\lor\; (\Delta t_{\mathrm{coach}} \ge 18) \;\lor\; \Big(\Delta t_{\mathrm{coach}} \ge 6 \;\land\; \big(k_{\mathrm{stuck}, t} \ge 3 \;\lor\; s_{\mathrm{shift}, t} = 1\big)\Big)
$$

When triggered, the Mini-Coach receives a single `512px` cropped frame with the coordinate ruler overlay, up to 5 recent action-effect records, and the previous strategy card. It generates up to 88 tokens with the forced prefix `'MODE: '` using greedy decoding and `prompt_lookup_num_tokens=20`. Output text is normalized to at most 5 non-empty lines and truncated to 420 characters to update `self.strategy_card` across four structured fields: `MODE`, `GOAL`, `CONTROLS`, and `TACTIC`.

## 3. Implementation Details

### 3.1. Startup and Model Loading Pipeline

The notebook optimizes I/O and initialization for offline Kaggle execution on `NvidiaRtxPro6000`:

- Copies Chromium binaries from the read-only input mount to `/tmp/browsers`, restores executable permissions, installs `.deb` dependencies plus offline `playwright` and `compressed-tensors` wheels, and launches `Xvfb :99` at `1920x1080x24` concurrently with weight preloading.
- Preloads `model.safetensors` into the OS page cache using `ThreadPoolExecutor(16)` and `os.pread` in `PIECE = 64 MiB` chunks while importing PyTorch and Transformers modules in parallel.
- Unpacks 4-bit QAT weights directly to `torch.bfloat16` during loading (`config.quantization_config['dequantize'] = True`) onto `cuda`, then invokes `remove_dispatch(model)` to strip per-layer `compressed-tensors` dispatch wrappers that add token-level overhead.

### 3.2. System Configuration and Constants

| Subsystem | Parameter / Constant | Implemented Value | Engineering Role |
|---|---|---|---|
| Infrastructure and Model | Model checkpoint | `google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2` | Dense 31B VLM dequantized to `bfloat16` on `cuda` |
| Infrastructure and Model | `PIECE`, reader threads | `64 MiB`, `16` threads (`os.pread`) | Warms OS page cache in parallel to reduce startup time |
| Episode Reset | `_reset_game` trigger | `elapsed_s < last_elapsed` or `(turns > 0 and elapsed_s <= 0.5 and not obs.last_action)` | Resets per-game state automatically on game transitions |
| Auto-Crop | $\tau_{\mathrm{bg}}$, $\rho_{\mathrm{act}}$ | `diff > 14`, active row/col fraction `> 0.02` | Separates playable canvas from static 4-corner borders |
| Auto-Crop | Span bounds and rescan cadence | Width/height $\ge 0.35$, not both $> 0.98$; rescan at $t \le 3$, $t \bmod 25 = 0$, $\mathrm{MAD}_t > 28.0$ | Prevents degenerate crops and refreshes after scene cuts |
| Coordinate Ruler | Grid ticks and normalized range | Fractions `0.2, 0.4, 0.6, 0.8` (labels `200`, `400`, `600`, `800`), grid `[0, 999]` | Visual anchors for clicking, dragging, and aiming |
| Frame Differencing | Signature size, $\tau_{\mathrm{stuck}}$, $\tau_{\mathrm{shift}}$ | `64x64` grayscale (`float32`), `MAD < 1.6`, `MAD > 28.0` | Detects static screens and major scene transitions |
| Mode Classifier | `motion_window`, real-time gate | `maxlen=10`, real-time when length $\ge 4$ and mean $\ge 0.35$ | Distinguishes real-time games from turn-based or static ones |
| Multi-Frame Input | Image resolutions | Real-time: `[384px, 576px+overlay]`; static: `704px+overlay`; 1-image RT fallback: `576px+overlay` | Balances motion perception against spatial detail |
| Actor VLM | Prefix, token cap, decoding | `START = '{"tool":"'`, `max_new=84`, `T=0.0` with `prompt_lookup_num_tokens=20` (if stuck $\ge 3$: `T=0.45`, `top_p=0.9`) | Enforces single-line JSON and speeds up greedy decoding |
| Scheduled Mini-Coach | Input, prefix, cap, schedule | `512px+overlay`, prefill `'MODE: '`, `max_new=88`, $t = 2$ or $\Delta t \ge 18$ or ($\Delta t \ge 6$ with stuck $\ge 3$ or shift) | Updates Strategy Card (max 5 lines, 420 chars) sequentially |
| Memory and Stuck-Escape | `recent_log`, drag guard, probes | `maxlen=5` (Actor reads last 4), `program_left_s > 0.15`, probes at $k_{\mathrm{stuck}, t} \ge 8$ and $k_{\mathrm{stuck}, t} \bmod 3 = 2$ | Logs `CHANGED`/`NO_CHANGE`/`REFUSED`, protects drags, breaks stalls |
| 11-Tool Validator | Parameter bounds and defaults | `sequence <= min(12, MAX_STEPS)`, `duration_frames` in `[0, 200]`, `scroll` `dx`/`dy` in `[-3000, 3000]`, `press_key` `120 ms`, `hold_keys` `350 ms`, `wait` `200 ms` | Strips invalid syntax and out-of-range fields (falls back to `Action('skip')`) |

## 4. Experimental Results and Limitation Analysis

### 4.1. Smoke Test and Leaderboard Evaluation

Local smoke testing runs inside the notebook for 30 seconds on `asteroid_capitalist` (automatically skipped when `KAGGLE_IS_COMPETITION_RERUN` is set), alongside Kaggle Public LB evaluation on `NvidiaRtxPro6000`:

| Version | Architecture Summary | Startup Time | Smoke Metrics (30s `asteroid_capitalist`) | Public LB |
|---|---|---|---|---|
| v1 (`basic-baseline`) | Baseline Gemma 4 31B | `47s` | Not recorded in v3 run | `0.075` |
| v2 (`drex-v2`) | Drex Max, control priors, stuck-escape | `3m39s` | Not recorded in v3 run | `0.083` |
| **v3 (`v3-gemma4-actor-coach`)** | **Gemma 4 31B, Auto-Crop, multi-frame, Sequence, Mini-Coach** | **`62s`** | **`14` turns, median `1.75s`, max `4.60s`, `coach_calls=1`, `multi_img=True`, `refused=0`** | **`0.113`** |

Observed smoke-test telemetry confirms stable runtime execution:

- Startup time of `62s` remains far below the 15-minute competition limit, adding `15s` over v1 while cutting startup time substantially relative to v2 (`3m39s`).
- Zero actions were rejected by the game environment (`refused=0`), verifying that JSON extraction (`<think>` stripping plus `raw_decode`) and 11-tool validation prevent malformed tool calls.
- Multi-frame inference ran without triggering the single-image fallback (`multi_img=True`), and the Mini-Coach fired exactly once (`coach_calls=1`, at turn $t = 2$) within the 30-second window.

### 4.2. Drivers of Improvement over v1 and v2

Raising the Public LB score from `0.075` (v1) and `0.083` (v2) to `0.113` (`+50.7%` over v1 and `+36.1%` over v2) stems from four interacting changes:

1. **Higher spatial accuracy**: Auto-Crop removes letterbox and pillarbox margins so the entire `[0, 999]` coordinate space covers the active playfield, while the yellow `200`, `400`, `600`, `800` edge ticks anchor menu clicks and target aiming.
2. **Temporal motion cues and sustained control**: The `[PREV, NOW]` pair exposes movement direction in real-time games, while `sequence` programs with trailing `duration_ms = 0` hold keys and mouse buttons across the `1.75s` median gap between turns.
3. **Strategic continuity and anti-repetition**: The 4-line Mini-Coach Strategy Card keeps objectives consistent across turns, while `recent_log` outcomes (`NO_CHANGE`, `REFUSED`) combined with tiered stuck-escape reduce repeated dead inputs on menus and stalled screens.
4. **Strict execution reliability**: Every generated action passes key, button, and numeric range validation with `Action('skip')` fallback, achieving `0` refused actions in the smoke run.

### 4.3. Architectural Bottlenecks and Limitations

Despite outperforming v1 and v2, the `0.113` score reflects structural limits of running a dense 31B VLM synchronously through HuggingFace Transformers:

1. **Inference latency too high for 20 FPS real-time play**: At a median reply latency of `1.75s` (`14` turns in 30 seconds, roughly `0.47 Hz`), an average of $1.75 \times 20 = 35$ frames elapse between consecutive decisions. Unpacking `gemma-4-31b-it-qat-w4a16-ct` into dense `bfloat16` without a dedicated serving engine or quantized matrix-multiplication kernels slows both multi-image prefill and autoregressive decoding. In fast dodging, reflex, or moving-target games, a 35-frame lag makes predictions stale before execution.
2. **Synchronous Mini-Coach stalls the control loop**: Because the Mini-Coach shares the GPU and executes inline before the Actor inside `step()`, every Coach turn performs two consecutive 31B VLM passes (up to 88 tokens for the Coach plus 84 tokens for the Actor). This drives peak latency to `4.60s`, spanning roughly $92$ frames without updated control. In fast-paced games, a single `4.60s` pause at turn $t = 2$ or during a scene transition is long enough to lose a life or end an episode.
3. **Decoding slowdown during stuck-escape sampling**: At $k_{\mathrm{stuck}, t} \ge 3$, switching to `do_sample=True` (`temperature=0.45`) disables `prompt_lookup_num_tokens=20`, removing n-gram speculative speedup precisely when rapid exploration is needed to break a stall.
4. **Sensitivity of fixed heuristics and blind menu probes**: Static thresholds ($\tau_{\mathrm{bg}} = 14$, $\tau_{\mathrm{stuck}} = 1.6$, $\tau_{\mathrm{shift}} = 28.0$, `0.35` motion ratio) can misclassify games with subtle animated backgrounds or puzzle games where valid moves alter only a few pixels. Likewise, the deterministic 4-action probe at $k_{\mathrm{stuck}, t} \ge 8$ helps dismiss simple title screens but cannot resolve multi-step state puzzles or high-frequency micro-control tasks.

These bottlenecks point directly to the next engineering steps: migrating to a higher-throughput serving backend with a lighter model for the fast control loop, decoupling strategic planning from the real-time critical path, and adding specialized perception or algorithmic controllers where pure VLM reaction speed is insufficient.
