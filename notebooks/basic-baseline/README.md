# Version v1: Gemma 4 31B Baseline on Transformers

This document describes the design, implementation details, and empirical results of **v1 (`basic-baseline`)** for the Kaggle *Generalist Gaming Agent* (GGA) competition. Version v1 establishes a pure vision-language model (VLM) baseline running offline on an `NvidiaRtxPro6000` GPU, serving `gemma-4-31b-it-qat-w4a16-ct` directly through `transformers` in a single-step observation-action loop. In the competition environment, v1 achieves a **47 s** startup time, completes **31 turns in 30 s** during the `asteroid_capitalist` smoke test (median latency **0.82 s**, max **1.27 s**, **0 refused actions**), and scores **0.075 on the Public LB**.

## 1. Problem Formulation and Objectives

The GGA benchmark requires a single offline `Agent` (no Internet access) to play a sequence of browser games across diverse genres without game-specific code. Each interaction follows the `gga.protocol` contract (API v1.3): games advance continuously in real time at $20\ \mathrm{FPS}$ with a decision grid point every $4$ frames ($200\ \mathrm{ms}$), without pausing during model inference. The `GGAInferenceServer` must start within $15$ minutes, each `Agent.step(obs, tools)` call has a hard timeout of $90\ \mathrm{s}$, and each evaluation game runs for $10$ minutes.

Agent performance is measured by the mean normalized score across $N$ games ($N = 16$ on the Public LB, comprising $4$ sample games and $12$ hidden games; $N = 16$ on the Private LB, comprising $16$ distinct hidden games):

$$
\bar{S} = \frac{1}{N} \sum_{i=1}^{N} \min\!\left(1,\; \max\!\left(0,\; \frac{v_i - v_i^{\mathrm{floor}}}{v_i^{\mathrm{human}} - v_i^{\mathrm{floor}}}\right)\right)
$$

where $v_i$ is the raw score on game $i$, $v_i^{\mathrm{floor}}$ is the floor baseline, and $v_i^{\mathrm{human}}$ is the human reference score.

Version v1 targets three engineering objectives:
1. Establish a reliable end-to-end offline pipeline on `NvidiaRtxPro6000` (offline weight loading, clean `Xvfb` and Chromium initialization, and `GGAInferenceServer` startup well under the $15$-minute limit).
2. Remove the artificial reply delay (`REPLY_SECONDS = 0.0`) from the starter template, add short-term action history, and forward refusal feedback (`obs.last_action`) to curb repeated invalid actions.
3. Measure quantitative baselines for startup time, `transformers` inference latency, and Public LB score to isolate architectural bottlenecks for v2 and v3.

## 2. Modeling and Architecture

### 2.1. Real-Time Lockstep Observation-Action Loop

The environment runs at frame rate $f_{\mathrm{fps}} = 20\ \mathrm{FPS}$ ($\Delta t_{\mathrm{frame}} = 50\ \mathrm{ms}$) with decision grid period $G = 4$ frames ($\Delta t_{\mathrm{grid}} = G / f_{\mathrm{fps}} = 200\ \mathrm{ms}$). At turn $t$, the agent receives an observation captured at frame $f_t$:

$$
o_t = \left(I_t,\; t_{\mathrm{el}, t},\; m_t,\; r_{t-1}\right)
$$

where $I_t \in \{0, \dots, 255\}^{H \times W \times 3}$ is the current frame (`obs.image`), $t_{\mathrm{el}, t}$ is elapsed episode time (`obs.elapsed_s`), $m_t$ holds game metadata (`description`, `controls`, and viewport dimensions $W \times H$), and $r_{t-1}$ is the execution status of the previous action (`obs.last_action`). Additional `Observation` fields (`obs.history`, `obs.frames`, `obs.held`, `obs.program`) and the `tools` argument are unused in v1.

When `Agent.step` incurs inference latency $\tau_t$ (`agent.thought_s`), the lockstep timing rule in `gga/protocol.py` registers the reply as arriving at frame:

$$
f_t^{\mathrm{recv}} = \max\!\left(f_t^{\mathrm{run}},\; f_t + \lfloor \tau_t \cdot f_{\mathrm{fps}} \rfloor\right)
$$

The action takes effect at the first grid point strictly after $f_t^{\mathrm{recv}}$, which also produces the next observation at frame:

$$
f_{t+1} = f_t + G \cdot \left\lceil \frac{f_t^{\mathrm{recv}} - f_t + 1}{G} \right\rceil
$$

Accordingly, a reply hits the immediate next grid point ($f_{t+1} = f_t + 4$, a $200\ \mathrm{ms}$ interval) only if it arrives within at most $G - 1 = 3$ frames ($150\ \mathrm{ms}$). At real-time speed, the elapsed wall-clock interval between consecutive observations is $\Delta t_t = (f_{t+1} - f_t) / f_{\mathrm{fps}}$.

### 2.2. Bounded Action History, Generation Policy, and Coordinate Projection

To prevent prompt growth over $10$-minute episodes, v1 maintains a fixed-size FIFO queue of length $K = 3$ (`deque(maxlen=3)`):

$$
\mathcal{H}_t = \left(s_{t-k}, \dots, s_{t-1}\right), \qquad k = \min(t, 3)
$$

storing the raw JSON strings of up to $3$ preceding actions. Episode transitions are detected whenever $t_{\mathrm{el}, t} < t_{\mathrm{el}, t-1}$, resetting internal state ($\mathcal{H}_t \leftarrow \emptyset$ and `self.last_action` reset to `"none"`).

The input frame $I_t$ is converted to RGB and aspect-ratio downscaled via `Image.thumbnail((768, 768))` to produce $\tilde{I}_t$ satisfying $\max(\tilde{W}, \tilde{H}) \le 768$. If $r_{t-1}$ reports a refusal (`ok is False` with a non-empty `error` string), the error message $e_{t-1}$ is appended to the user prompt.

The agent appends a fixed prefix $p_0$ equal to `{"tool":"` immediately after the chat template generation header and generates at most $L_{\max} = 64$ tokens using greedy decoding (`do_sample=False`) paired with prompt-lookup speculative decoding (`prompt_lookup_num_tokens=20`):

$$
y_{t,j} = \arg\max_{v \in \mathcal{V}} P_\theta\!\left(v \mid R,\; \tilde{I}_t,\; m_t,\; \mathcal{H}_t,\; e_{t-1},\; p_0,\; y_{t,<j}\right), \qquad j = 1, \dots, L \le 64
$$

The concatenated output $s_t = p_0 \oplus y_t$ is parsed for its first JSON object via `json.JSONDecoder().raw_decode`. Every coordinate pair $(u, v)$ on the normalized $[0, 999]^2$ grid (applied to both top-level `params` and each element of `params["steps"]`) is mapped to integer viewport pixels $(x, y) \in \{0, \dots, W - 1\} \times \{0, \dots, H - 1\}$ by `to_pixels`:

$$
x = \left\lfloor \frac{\min(\max(\lfloor u \rfloor, 0), 999) \cdot (W - 1)}{999} \right\rfloor, \qquad y = \left\lfloor \frac{\min(\max(\lfloor v \rfloor, 0), 999) \cdot (H - 1)}{999} \right\rfloor
$$

If JSON decoding or `tool` lookup raises `ValueError`, `TypeError`, `KeyError`, or `AttributeError`, the agent returns the safe fallback `Action('skip')`.

### 2.3. Inference Pipeline

```mermaid
flowchart LR
    Env["Game Runtime (20 FPS, 200 ms grid)"] -->|"obs (image, info, last_action)"| Pre["Episode Reset and Preprocess (RGB, thumbnail 768x768)"]
    Pre --> Prompt["Prompt Builder (RULES, brief, history k=3, refusal)"]
    Prompt -->|"chat template + START prefix"| VLM["Gemma 4 31B BF16 (greedy, lookup=20, max_new_tokens=64)"]
    VLM -->|"decoded token suffix"| Parse["raw_decode and to_pixels (0..999 to WxH)"]
    Parse -->|"Action(tool, params) or fallback skip"| Env
```

## 3. Implementation Details

### 3.1. Execution Environment and Model-Loading Optimizations

The notebook [gga-basic-baseline.ipynb](gga-basic-baseline.ipynb) is configured via [kernel-metadata.json](kernel-metadata.json) for `NvidiaRtxPro6000` (Internet disabled, GPU enabled) using model source `google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2`. Startup (Cell 1) applies four optimizations to reach readiness in **47 s**:

1. **Parallel Chromium setup**: Copies `{kit}/browsers` to `/tmp`, restores executable permissions (`chmod -R +x`), and installs `.deb` packages via a background `subprocess.Popen` call while the main process reads model weights. A virtual display is started via `Xvfb :99 -screen 0 1920x1080x24`, while `playwright` and `compressed-tensors` are installed offline from `{kit}/wheels`.
2. **Multithreaded page-cache warm-up**: Because `/kaggle/input` throttles single-stream throughput, the notebook prefetches `model.safetensors` in `PIECE = 64 MiB` chunks using `os.pread` across a `ThreadPoolExecutor(16)`, overlapping I/O with importing `torch` and `transformers` and loading `AutoProcessor`.
3. **Direct 4-bit QAT dequantization to `bfloat16` on GPU**: Sets `config.quantization_config['dequantize'] = True` and loads with `AutoModelForImageTextToText.from_pretrained(..., dtype=torch.bfloat16, device_map='cuda')`, fitting the full `bfloat16` weights into the RTX Pro 6000 VRAM.
4. **Removal of `compressed-tensors` wrappers**: Calls `remove_dispatch(model)` right after loading to strip per-layer dispatch hooks that otherwise add per-token decode overhead.

### 3.2. Source Configuration Reference

| Component | Parameter / Symbol | Value in Code | Role |
|---|---|---|---|
| Hardware & Runtime | `machine_shape`, `enable_internet` | `NvidiaRtxPro6000`, `false` | Offline Kaggle execution |
| Model Weights | `model_sources` | `gemma-4-31b-it-qat-w4a16-ct/2` | 4-bit QAT dequantized to `torch.bfloat16` |
| Parallel Weight Read | `PIECE`, `ThreadPoolExecutor` workers | `64 MiB` (`64 * 2**20`), `16` threads | Page-cache warm-up via `os.pread` |
| Virtual Display | `Xvfb` | `:99`, `1920x1080x24` | Provides `DISPLAY=:99` for Playwright and Chromium |
| Image Preprocessing | `frame.thumbnail` | `(768, 768)`, `RGB` | Aspect-preserving downscale of single `obs.image` |
| Action History | `HISTORY_LEN` | `3` (`deque(maxlen=3)`) | Raw JSON strings of the last 3 turns |
| Artificial Reply Delay | `REPLY_SECONDS` | `0.0` s | Responds immediately once decoding completes |
| Format Prefix | `START` | `'{"tool":"'` | Appended after chat template to suppress preamble |
| Token Generation | `max_new_tokens`, `do_sample` | `64`, `False` | Short-horizon greedy decoding |
| Speculative Lookup | `prompt_lookup_num_tokens` | `20` | Exact n-gram drafting from `RULES` and prompt history |
| Coordinate Grid | `to_pixels` | `[0, 999]` to `[0, W-1] x [0, H-1]` | Integer floor scaling |
| Local Smoke Test | `GAME`, `PLAY_SECONDS`, `AGENT_VIEW` | `'asteroid_capitalist'`, `30`, `False` | Skipped when `KAGGLE_IS_COMPETITION_RERUN` is set |

### 3.3. Prompt Structure and Action Parsing

The system prompt (`RULES`) frames the real-time browser-game task and provides JSON schemas for four tools:
- `click`: left-click at `(x, y)`.
- `move`: move the pointer to `(x, y)` without clicking.
- `press_key`: tap a single key (for example, `"Space"`).
- `sequence`: a `steps` list containing `keys`, `buttons`, `(x, y)`, and `duration_ms` (the `RULES` example shows a single step with `duration_ms: 0` to hold inputs until the next turn).

The user prompt (`brief`) pairs $\tilde{I}_t$ with the game description (`obs.info['description']`), control instructions (`obs.info['controls']`), the semicolon-delimited 3-action history (`Recent actions: ...`), an optional refusal warning (`Last action was refused: <error>. Pick a valid action.`), and the closing cue `Your action:`.

Appending `START = '{"tool":"'` before `model.generate` forces immediate tool-name and parameter completion without free-form commentary. Meanwhile, `prompt_lookup_num_tokens=20` drafts repeating JSON syntax directly from `RULES` and `Recent actions` so the model verifies multiple tokens per forward pass while preserving exact greedy outputs. On decode, `json.JSONDecoder().raw_decode` extracts the first valid JSON object and discards trailing text; any missing `'tool'` key or malformed structure falls back to `Action('skip')` instead of crashing the evaluation server.

At the end of the notebook (Cell 7), `/kaggle/working/agent.py` is written with `from __main__ import Agent` and handed to `GGAInferenceServer().run()`.

## 4. Empirical Results and Bottleneck Analysis

### 4.1. Observed Metrics

All figures below are directly observed from the `NvidiaRtxPro6000` commit run and Kaggle evaluation submission:

| Metric | Observed Value | Measurement Condition |
|---|---|---|
| Startup Time | **47 s** | Offline package install, 16-thread read, Gemma 4 31B BF16 load, Chromium init |
| Decision Turns (Smoke Test) | **31 turns** | `asteroid_capitalist`, $30\ \mathrm{s}$ duration |
| Median Inference Latency (`median`) | **0.82 s / turn** | `agent.thought_s` across 31 turns |
| Maximum Inference Latency (`max`) | **1.27 s / turn** | Peak turn latency in the 30 s smoke test |
| Refused Actions (`refused`) | **0** | $31/31$ ($100\%$) valid schema compliance |
| **Public LB Score** | **`0.075`** | Normalized mean across 16 games (4 sample + 12 hidden) |

Cross-checking the lockstep model in Section 2.1 against observed timing: at median latency $\tau_{\mathrm{med}} = 0.82\ \mathrm{s}$, $\lfloor 0.82 \times 20 \rfloor = 16$ frames elapse during inference, placing the next grid observation at $\Delta f = 4 \cdot \lceil (16 + 1) / 4 \rceil = 20$ frames ($1.00\ \mathrm{s}$). This matches the observed smoke-test period of $30\ \mathrm{s} / 31\ \mathrm{turns} \approx 0.97\ \mathrm{s/turn}$, yielding an effective control rate of roughly **1.0 Hz** compared to the environment's **5.0 Hz** maximum grid cadence.

### 4.2. Root Causes of the `0.075` Public LB Ceiling

Despite fast startup ($47\ \mathrm{s}$ vs. the $15$-minute cap) and $100\%$ JSON validity on the smoke test, five structural limitations cap v1 at `0.075`:

1. **Latency bottleneck and single-action responses**: At $0.82\ \mathrm{s}$ median latency ($1.27\ \mathrm{s}$ peak), $16$ to $26$ game frames pass before an action lands. Because v1 mostly emits isolated actions (`click`, `press_key` with a $100\ \mathrm{ms}$ default hold) or single-step `sequence` calls, the agent spends most of each second idle or acting on stale state in real-time action games.
2. **Motion blindness and low spatial resolution**: Each turn supplies only a single static frame `obs.image` scaled to $768 \times 768$ (including letterbox borders or surrounding browser chrome) while ignoring `obs.frames` and `obs.history`. From one snapshot, the VLM cannot infer velocity, projectile trajectories, enemy headings, or whether the previous action visibly changed the screen.
3. **No stuck detection under greedy decoding**: Combining `do_sample=False` with a 3-item raw JSON history and no image-difference signal or repetition penalty traps the agent in deterministic loops on menus, wall corners, or non-interactive buttons.
4. **No long-horizon memory or planning**: Forcing `START = '{"tool":"'` cuts decode latency but eliminates reasoning tokens and cross-turn state tracking. Across $10$-minute puzzle, resource-management, or multi-stage games, a 3-action sliding window cannot sustain multi-step plans.
5. **Underused tool space and protocol state**: `RULES` documents only $4$ of the $11$ `gga.protocol` tools (omitting `drag`, `scroll`, `hold_keys`, `key_down`, `key_up`, and `wait`), and the agent ignores `obs.held` and `obs.program_left_s`, risking premature interruption of active programs and missing drag or scroll interactions required by hidden games.

### 4.3. Evolution Toward v2 and v3

The bottlenecks identified in v1 directly motivated two follow-up architectures:
- **v2 (`notebooks/drex-v2/`, Public LB `0.083`)**: Evaluates a discrete 255-action policy model (Drex Max) augmented with control priors parsed from `obs.info['controls']` and pixel-difference stuck detection to break static loops.
- **v3 (`notebooks/v3-gemma4-actor-coach/`, Public LB `0.113`)**: Keeps the exact same Gemma 4 31B weights as v1 while redesigning the agent around playfield auto-cropping for higher effective pixel density, multi-frame visual inputs for motion perception, multi-step `sequence` control, and a separate Coach role for persistent tactical memory. Raising Public LB from `0.075` to `0.113` ($+50.7\%$) without changing model weights confirms that v1 was bottlenecked primarily by perception and control architecture rather than base VLM capacity.
