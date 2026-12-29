# Version v2: Drex Max with Soft Control Prior and Stuck-Escape

This document describes the architecture, mathematical formulation, implementation details, and empirical evaluation of agent `v2` (`nguyendanglong0708/gga-drex-max-v2`) for the Kaggle Generalist Gaming Agent (GGA) competition. Moving away from the autoregressive vision-language baseline in `v1` (Gemma 4 31B, Public LB `0.075`), `v2` adopts the single-forward-pass decision model **Drex Max** (`nace-ai/drex-max/Transformers/v1/1`) over a fixed 255-way discrete action space. It pairs model probabilities with three lightweight control mechanisms: a soft control prior (`build_control_prior`), visual stuck detection with multiplicative action penalties (`frame_signature` and `action_penalties`), and uninterrupted continuous key holding (`Action('skip')`). On the public leaderboard, `v2` achieves **Public LB `0.083`** (`+0.008` over `v1`), with a `3m39s` startup time, `23` turns in a `30s` local run, `1.02s` median decision latency, and `0` refused actions.

## 1. Problem Context and Motivation

Under the GGA protocol, a single offline agent plays 32 unseen browser games sequentially in real time at `20 FPS` (up to `10` minutes per game), while each game continues running during model inference. The `v1` baseline uses a general-purpose vision-language model (Gemma 4 31B) that decodes actions token by token. Although it reaches `0.075` Public LB, free-form text generation introduces syntactic decoding uncertainty and leaves the agent prone to repeating ineffective inputs on title screens or map corners.

Version `v2`, implemented in [gga-drex-v2.ipynb](gga-drex-v2.ipynb), addresses these failure modes with four direct changes:

1. **Single-forward-pass action scoring**: Instead of autoregressive token generation, `DecisionModel` (`nace-ai/drex-max/Transformers/v1/1`) scores all 255 fixed choices simultaneously through `readout.safetensors` and outputs a probability vector in one forward pass.
2. **Zero artificial reply delay**: Setting `REPLY_SECONDS = 0.0` removes the post-inference `time.sleep` throttle so every action executes as soon as inference completes.
3. **Soft control prior**: Parsing `obs.info['controls']` and `obs.info['description']` down-weights unmentioned keys while keeping core controls and screen clicks active for menus and start buttons.
4. **Visual stuck-escape and smooth key holding**: Comparing consecutive `64 x 64` grayscale frames penalizes repeated actions that leave the screen static, while emitting `Action('skip')` sustains continuous movement keys without a `40 ms` release gap when the scene is advancing.

## 2. Mathematical Formulation and Architecture

### 2.1. Fixed 255-Way Discrete Action Space

The Drex Max multiple-choice readout (`QUESTION['type'] = 'choice'`) supports up to 255 options. The action space $\mathcal{A}$ (`OPTIONS`, `OPTION_ITEMS`) has cardinality $\lvert \mathcal{A} \rvert = 255$ and is partitioned into three disjoint subsets:

$$
\mathcal{A} = \mathcal{A}_{\mathrm{wait}} \cup \mathcal{A}_{\mathrm{key}} \cup \mathcal{A}_{\mathrm{click}}, \qquad \lvert \mathcal{A} \rvert = 1 + 59 + 195 = 255
$$

Each subset is defined as follows:

- **Wait action ($\mathcal{A}_{\mathrm{wait}}$, size 1)**: Contains the single option `'wait'` (mapped to `None`), which emits `Action('wait', {'duration_ms': 1, 'release_inputs': True})` to release all currently held keys and mouse buttons.
- **Keyboard keys and pairs ($\mathcal{A}_{\mathrm{key}}$, size 59, defined in `KEYS`)**: Each element $a \in \mathcal{A}_{\mathrm{key}}$ represents a key list $K(a)$ labeled `'hold ' + ' and '.join(K(a))`, comprising:
  - 15 core control keys: `Space`, `Enter`, `ArrowLeft`, `ArrowRight`, `ArrowUp`, `ArrowDown`, `w`, `a`, `s`, `d`, `Shift`, `Control`, `Escape`, `Tab`, `Backspace`.
  - 32 remaining single alphanumeric keys: 22 letters from `bcefghijklmnopqrtuvxyz` (excluding `w`, `a`, `s`, `d`) and 10 digits from `0` through `9`.
  - 4 diagonal arrow pairs: $\{\mathrm{ArrowUp}, \mathrm{ArrowDown}\} \times \{\mathrm{ArrowLeft}, \mathrm{ArrowRight}\}$.
  - 4 diagonal WASD pairs: $\{w, s\} \times \{a, d\}$.
  - 4 movement-plus-jump pairs: $\{\mathrm{ArrowLeft}, \mathrm{ArrowRight}, a, d\} \times \{\mathrm{Space}\}$.
- **Discrete click grid ($\mathcal{A}_{\mathrm{click}}$, size 195, defined by `GRID = (15, 13)`)**: Covers the viewport uniformly with $G_x = 15$ columns and $G_y = 13$ rows ($15 \times 13 = 195$). The normalized center $(x_c, y_r) \in (0, 1)^2$ of cell $(c, r)$ in `CELLS` is:

$$
x_c = \frac{c + 0.5}{15}, \quad y_r = \frac{r + 0.5}{13}, \qquad c \in \{0, \dots, 14\}, \quad r \in \{0, \dots, 12\}
$$

For a viewport of width $W$ (`obs.info['width']`) and height $H$ (`obs.info['height']`), the pixel coordinates $(u_c, v_r)$ passed to `Action('click', ...)` are rounded to the nearest integer:

$$
u_c = \operatorname{round}\!\left(x_c (W - 1)\right), \qquad v_r = \operatorname{round}\!\left(y_r (H - 1)\right)
$$

### 2.2. Scoring Rule and Soft Control Prior

At turn $t$, `DecisionModel.predict` takes the RGB screenshot $I_t$ (downscaled in place with aspect ratio preserved via `frame.thumbnail((640, 640))`) and the text state $x_t$, returning a raw probability vector $p_\theta(\cdot \mid I_t, x_t) \in [0, 1]^{255}$ (`raw_probs`). The agent selects an action by multiplying raw probabilities with a per-game control prior $\pi_{\mathrm{ctrl}}$ and an online penalty vector $\rho_t$:

$$
s_t(a) = p_\theta(a \mid I_t, x_t) \cdot \pi_{\mathrm{ctrl}}(a) \cdot \rho_t(a), \qquad \hat{a}_t = \arg\max_{a \in \mathcal{A}} s_t(a)
$$

Because $\log$ is strictly increasing on $(0, +\infty)$, this multiplicative rule is equivalent to additive logit biasing in log-probability space:

$$
\hat{a}_t = \arg\max_{a \in \mathcal{A}} \left[ \log p_\theta(a \mid I_t, x_t) + \log \pi_{\mathrm{ctrl}}(a) + \log \rho_t(a) \right]
$$

The prior vector $\pi_{\mathrm{ctrl}} \in \mathbb{R}_+^{255}$ is computed once at the start of each game inside `_reset_game` (triggered whenever `obs.elapsed_s < self.last_elapsed`) by `build_control_prior`. Let $T$ denote the lowercased concatenation of `controls_text` and `description_text`. The mentioned-key set $M(T)$ is extracted using keyword rules (`arrow`, `left/right`, `up/down`, `cursor key`, `wasd`, `space`, `enter`/`return`, `shift`, `ctrl`/`control`, `esc`, `tab`, plus `left` or `right` when `click` is absent), combined with the standalone alphanumeric regex `(?<![a-z0-9])([a-z0-9])(?![a-z0-9])` and digit-range checks covering `1` to `9`, `1` to `5`, or `1` to `4`.

Let $\mathcal{K}_{\mathrm{safe}} = \{\mathrm{Space}, \mathrm{Enter}, \mathrm{ArrowLeft}, \mathrm{ArrowRight}, \mathrm{ArrowUp}, \mathrm{ArrowDown}, w, a, s, d\}$ (`SAFE_FLOOR_KEYS`), and let $\mathbb{I}_{\mathrm{mouse}}(T) \in \{0, 1\}$ equal $1$ if $T$ contains any of `mouse`, `click`, `aim`, `drag`, or `cursor`. The prior weight $\pi_{\mathrm{ctrl}}(a)$ is assigned piecewise:

$$
\pi_{\mathrm{ctrl}}(a) = \begin{cases}
0.85, & a \in \mathcal{A}_{\mathrm{wait}}, \\
1.15, & a \in \mathcal{A}_{\mathrm{key}},\; K(a) \subseteq M(T), \\
0.75, & a \in \mathcal{A}_{\mathrm{key}},\; K(a) \not\subseteq M(T) \text{ and } K(a) \subseteq \mathcal{K}_{\mathrm{safe}}, \\
0.35, & a \in \mathcal{A}_{\mathrm{key}},\; K(a) \not\subseteq M(T) \text{ and } K(a) \not\subseteq \mathcal{K}_{\mathrm{safe}}, \\
1.05, & a \in \mathcal{A}_{\mathrm{click}},\; \mathbb{I}_{\mathrm{mouse}}(T) = 1, \\
0.90, & a \in \mathcal{A}_{\mathrm{click}},\; \mathbb{I}_{\mathrm{mouse}}(T) = 0.
\end{cases}
$$

In log space, the `0.35` weight imposes a bias of $\ln(0.35) \approx -1.050$ against unmentioned non-core keys, whereas click actions drop at most to `0.90` ($\ln(0.90) \approx -0.105$) so menu and start buttons remain accessible even in keyboard-only games.

### 2.3. Visual Stuck Detection and Online Escape Penalties

To detect ineffective inputs, `frame_signature` resizes the RGB frame $I_t$ to $64 \times 64$ with bilinear interpolation (`Image.BILINEAR`) and converts it to `float32` grayscale (`'L'`), yielding a signature matrix $S_t \in [0, 255]^{64 \times 64}$. For $t \ge 1$, the mean absolute difference (MAD) between consecutive turns is:

$$
d_t = \frac{1}{64 \times 64} \sum_{i=1}^{64} \sum_{j=1}^{64} \lvert S_t(i, j) - S_{t-1}(i, j) \rvert
$$

Using threshold $\tau_{\mathrm{mad}} = 1.8$, the binary change flag $b_t \in \{0, 1\}$ (`screen_changed`), consecutive stuck counter $c_t$ (`stuck_steps`), and online penalty vector $\rho_t \in (0, 1]^{255}$ (`action_penalties`, initialized to $\rho_0 \equiv 1$) update at each turn:

- **Static screen ($d_t < 1.8$)**: Set $b_t = 0$ (`screen_changed = False`), increment $c_t = c_{t-1} + 1$, and apply exponential decay to the previous action $\hat{a}_{t-1}$:

$$
\rho_t(\hat{a}_{t-1}) = 0.35 \cdot \rho_{t-1}(\hat{a}_{t-1}), \qquad \rho_t(a) = \rho_{t-1}(a) \quad \forall a \neq \hat{a}_{t-1}
$$

- **Advancing screen ($d_t \ge 1.8$)**: Set $b_t = 1$ (`screen_changed = True`), reset $c_t = 0$, and relax all penalties toward `1.0`:

$$
\rho_t(a) = \min\!\left(1.0,\; 1.25 \cdot \rho_{t-1}(a) + 0.05\right), \qquad \forall a \in \mathcal{A}
$$

- **Refusal penalty**: If `obs.last_action` is a dictionary with `ok is False`, apply an additional multiplicative penalty to $\hat{a}_{t-1}$:

$$
\rho_t(\hat{a}_{t-1}) \leftarrow 0.25 \cdot \rho_t(\hat{a}_{t-1})
$$

- **Context-level warning**: When $c_t \ge 2$, the text state $x_t$ (containing `Brief`, `Controls`, and the last 4 action labels from `deque(maxlen=4)`) appends the line `Warning: screen unchanged for {c_t} turns; try a different input or click a button.` This shifts both the post-hoc score via $\rho_t$ and the model's own distribution $p_\theta$.

### 2.4. Smooth Key Holding Without Release Stutter

Let $\mathcal{K}_{\mathrm{tap}} = \{\mathrm{Space}, \mathrm{Enter}, \mathrm{Escape}, \mathrm{Tab}, \mathrm{Backspace}\}$ (`TAP_KEYS`) denote keys that require rising-edge re-presses. For any selected keyboard action $\hat{a}_t \in \mathcal{A}_{\mathrm{key}}$, continuity is checked via $K(\hat{a}_t) \cap \mathcal{K}_{\mathrm{tap}} = \emptyset$ (`is_continuous`). The dispatched input command $u(\hat{a}_t)$ is:

$$
u(\hat{a}_t) = \begin{cases}
\mathrm{skip}, & \text{if } \hat{a}_t = \hat{a}_{t-1} \land K(\hat{a}_t) \cap \mathcal{K}_{\mathrm{tap}} = \emptyset \land b_t = 1, \\
\mathrm{sequence}(\mathrm{release}\ 40\mathrm{ms},\; \mathrm{hold}\ K(\hat{a}_t)), & \text{otherwise.}
\end{cases}
$$

In code, the first branch returns `Action('skip')`, keeping continuous movement keys (such as `ArrowRight`, `w`, or `w and d`) held smoothly across turns without inserting a `40 ms` release pause while the screen is progressing. The second branch returns `Action('sequence', {'steps': [{'keys': [], 'duration_ms': 40}, {'keys': target, 'duration_ms': 0}]})`, guaranteeing a `40 ms` release before re-pressing `TAP_KEYS` (including pairs such as `ArrowRight and Space`), switching keys, or re-triggering a held key after a static frame ($b_t = 0$).

### 2.5. Per-Turn Decision Flow

```mermaid
flowchart LR
    Obs["Observation (image, info, elapsed_s)"] --> Reset{"elapsed_s < last_elapsed?"}
    Reset -->|"Yes"| Prior["build_control_prior: pi_ctrl (255)"]
    Reset -->|"No"| Sig["frame_signature (64x64 grayscale)"]
    Prior --> Sig
    Sig --> Stuck["MAD < 1.8 and refusal check: rho_t"]
    Stuck --> State["Build state (Brief, Controls, 4 actions, warning)"]
    State --> Model["DecisionModel.predict (max 640x640): p_theta"]
    Model --> Score["Argmax of p_theta * pi_ctrl * rho_t"]
    Score --> Exec{"Action type?"}
    Exec -->|"wait"| ActWait["Action('wait', release_inputs=True)"]
    Exec -->|"key"| Hold{"Same key, continuous, screen changed?"}
    Hold -->|"Yes"| ActSkip["Action('skip')"]
    Hold -->|"No"| ActSeq["Action('sequence': 40ms release + hold)"]
    Exec -->|"click"| ActClick["Action('click', u_c, v_r)"]
```

## 3. Implementation Details

The full implementation resides in [gga-drex-v2.ipynb](gga-drex-v2.ipynb), with Kaggle execution metadata in [kernel-metadata.json](kernel-metadata.json).

### 3.1. Offline Runtime and Parallel Weight Prefetch

- **Execution environment**: Offline Kaggle Notebook (`enable_internet: false`), GPU `NvidiaRtxPro6000`, virtual framebuffer `Xvfb :99 -screen 0 1920x1080x24`, and seed `GGA_SEED = '0'`.
- **16-thread weight prefetch**: Because `/kaggle/input` exhibits low single-stream read throughput, the setup cell pre-reads all `*.safetensors` files in `PIECE = 64 * 2**20` (`64 MiB`) chunks via `ThreadPoolExecutor(16)` to warm the OS page cache while concurrently importing `drex_max.model.DecisionModel` and installing Chromium/Playwright into `/tmp/browsers`.
- **Competition rerun guard**: The local play cell (`GAME = 'asteroid_capitalist'`, `PLAY_SECONDS = 30`) is wrapped in `if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):` so evaluation reruns skip local simulation. Serving exports `/kaggle/working/agent.py` and starts `GGAInferenceServer().run()`.

### 3.2. Hyperparameters and Constants

| Component | Symbol / Code Identifier | Value | Engineering Role |
|---|---|---|---|
| Core model | `model_sources` / `DecisionModel` | `nace-ai/drex-max/Transformers/v1/1` | Single-forward-pass 255-way readout (`readout.safetensors`) |
| Weight prefetch | `PIECE`, `ThreadPoolExecutor` | `64 MiB`, `16` threads | Parallel OS cache warming for `*.safetensors` |
| Reply throttle | `REPLY_SECONDS` | `0.0` s | Dispatch actions immediately after inference |
| Action space | `KEYS`, `GRID`, `OPTIONS` | `1` wait + `59` key + `15 x 13 = 195` click | Fixed `255`-choice action vocabulary |
| Key prior weights | `build_control_prior` | `1.15` (mentioned), `0.75` (`SAFE_FLOOR_KEYS`), `0.35` (other) | Suppress unmentioned stray keys while preserving core controls |
| Click / wait priors | `build_control_prior` | `1.05` (mouse terms), `0.90` (other clicks), `0.85` (`wait`) | Keep UI clicks usable and slightly discourage idle waits |
| Visual signature | `frame_signature` | `64 x 64`, `Image.BILINEAR`, grayscale `float32` | Compact frame descriptor for turn-to-turn pixel delta |
| Stuck threshold | `mad < 1.8` | `1.8` (intensity scale `[0, 255]`) | Classify static vs. advancing frames |
| Stuck decay | `action_penalties[last_idx]` | Multiply by `0.35` per static turn | Exponentially suppress ineffective repeated actions |
| Penalty recovery | `action_penalties` | `min(1.0, p * 1.25 + 0.05)` | Gradually restore weights to `1.0` once screen advances |
| Refusal penalty | `obs.last_action['ok'] is False` | Multiply by `0.25` | Penalize actions rejected by the game environment |
| Prompt warning | `self.stuck_steps >= 2` | `2` consecutive static turns | Append stuck warning to model text state |
| Action history | `self.recent_actions` | `deque(maxlen=4)` | Provide last 4 chosen action labels as text context |
| Model input size | `frame.thumbnail((640, 640))` | Max `640 x 640` px | Downscale screenshot before `model.predict` |
| Tap keys | `TAP_KEYS` | `{'Space', 'Enter', 'Escape', 'Tab', 'Backspace'}` | Force `40 ms` release before re-press for rising-edge triggers |
| Sequence timing | `Action('sequence', ...)` | `duration_ms = 40` (release), `duration_ms = 0` (hold) | Separate distinct key presses on change or tap |

## 4. Empirical Results and Architectural Bottlenecks

### 4.1. Quantitative Comparison (`v1` vs. `v2`)

Results are drawn from the experiment log in [README.md](../../README.md) and the `30s` local validation run on `asteroid_capitalist`:

| Metric | `v1` (`basic-baseline`, Gemma 4 31B) | `v2` (`drex-v2`, Drex Max) | Delta / Observation |
|---|---|---|---|
| Public LB | `0.075` | **`0.083`** | `+0.008` absolute (`+10.7%` relative) |
| Server startup time | `47s` | `3m39s` (`219s`) | `4.66x` slower, still within the `15 min` startup limit |
| Turns in 30s local run (`asteroid_capitalist`) | Not directly comparable | `23` turns | Mean decision rate of `~0.77` turns/s |
| Median decision latency (30s local) | Not directly comparable | `1.02s` / turn | Spans `~20` game frames at `20 FPS` per decision |
| Refused actions (`refused`) | Not directly comparable | `0` | Zero protocol or schema rejections |

### 4.2. Bottleneck Diagnosis and Architectural Ceiling

Although `v2` raises Public LB from `0.075` to `0.083` with `0` refused actions, four structural bottlenecks cap its score:

1. **High startup cost (`3m39s`) and `~1.02s` per-turn inference latency**: Even with 16-thread prefetching of `*.safetensors`, disk loading, `DecisionModel(weights)` initialization, and Chromium setup consume `219s` (compared to `47s` in `v1`). More critically, at `20 FPS` real-time execution, a `1.02s` median decision time means roughly `20` frames elapse between screenshot capture and action execution. In action, dodging, or platforming games that require sub-`200 ms` reactions, this latency degrades control accuracy even with `REPLY_SECONDS = 0.0`.
2. **Expressivity ceiling of the fixed 255-way action space**:
   - **Coarse click quantization**: A `15 x 13` grid imposes step sizes of `6.67%` horizontally and `7.69%` vertically, yielding worst-case positional errors of half a cell (`~3.3%` width and `~3.8%` height). Small UI buttons, dense board tiles, and moving targets frequently fall between cell centers.
   - **Missing pointer primitives and extended key chords**: The fixed vocabulary cannot express mouse `drag`, pointer `hover`/`move`, double-click, or key combinations absent from the 59 entries in `KEYS` (such as `Shift + ArrowRight`, `z + ArrowLeft`, or three-key chords like `w + d + Space`).
3. **Single-frame perception without multi-step planning**: Each `model.predict` call receives only a single screenshot `images: [frame]` (max `640 x 640`) plus 4 text action labels. The model cannot infer object velocity, acceleration, or trajectory from consecutive frames, and a single-pass classifier has no mechanism for multi-turn planning or high-level strategy updates.
4. **Heuristic brittleness in `build_control_prior` and global MAD stuck detection**:
   - Scanning all of `description_text` with `(?<![a-z0-9])([a-z0-9])(?![a-z0-9])` matches ordinary English single-letter words such as `'a'` and `'i'`, falsely adding keys `a` and `i` to `mentioned` and distorting their priors.
   - Global `64 x 64` grayscale MAD with a fixed `1.8` threshold is sensitive to visual noise: background animations, timers, or particle effects can keep `mad >= 1.8` while the player is stuck (preventing escape penalties), whereas dark scenes or subtle grid moves can yield `mad < 1.8` on valid progress (triggering false `0.35` penalties).

These bottlenecks directly motivate `v3` and subsequent iterations to separate fast low-level control from periodic strategic planning (Actor and Coach), add multi-frame visual inputs with active viewport cropping, and move beyond the 255-option discrete readout.
