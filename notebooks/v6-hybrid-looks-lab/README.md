# Versions v6 and v6.1: Hybrid B20+ (Solvers, Looks, LabWorker, and Synchronization Guards)

Technical documentation for the generalist gaming agent **v6 (`0.389` Public LB)** and its refinement **v6.1 (`0.410` Public LB)** in the Kaggle Generalist Gaming Agent (GGA) competition (`gga.protocol` v1.3). The system builds on Qwen3.8-Flash-Next served via SGLang on an NVIDIA RTX Pro 6000 GPU (96 GB VRAM, Blackwell SM120, fully offline) using a four-layer hybrid architecture: pixel solvers for the four public sample games (`USE_SOLVERS = True`), seven core fixes from the B2 lineage, the `Looks` appearance-based object tracker, the asynchronous `LabWorker` replay thread, and synchronization guards coordinating Actor, Coach, and Controller.

## 1. Problem Formulation and Evolution from v5 to v6 / v6.1

### 1.1. Public LB Decomposition and Run-to-Run Variance

The GGA public leaderboard evaluates an agent across $16$ games in a single run of up to $9$ hours ($10$ minutes per game), consisting of $4$ public sample games (`asteroid_capitalist`, `blarglike`, `cavebots`, `off_line`) and $12$ hidden games:

$$
\mathrm{LB}_{\mathrm{pub}} = \frac{4}{16}\bar{s}_{\mathrm{sample}} + \frac{12}{16}\bar{s}_{\mathrm{hidden}}
$$

By contrast, the Private LB evaluates $16$ completely unseen hidden games ($0/16$ sample games). Version `v5` (`notebooks/v5-pure-ozertuu/`, Pure Generalist without sample solvers) scored `0.189` Public LB. Empirical community data (`goodpjw2008`, $68$ submissions across $19$ minor variants of the `ozertuu v21` branch with sample solvers) shows a mean score of $\mu = 0.362$ with an empirical standard deviation of $\sigma \approx 0.020$ (measured $0.019$, roughly $80\%$ falling in $[0.341, 0.384]$, $p = 0.64$). Two consequences follow:

1. Reattaching the $4$ sample solvers to the `v5` base only yields a floor around $0.24$ to $0.25$ from $\frac{4}{16}\bar{s}_{\mathrm{sample}}$ and an expected total near $0.365$, which is insufficient to clear $0.40$ on merit.
2. Raising $\bar{s}_{\mathrm{hidden}}$ (which governs both Public LB and Private LB) requires addressing four structural bottlenecks in the Actor, Coach, and Controller loop on hidden games.

### 1.2. Structural Bottlenecks and Upgrades in v6 and v6.1

- **Object-blind 5 Hz controller**: On real games, key-correlated motion detection (`s.me()`) frequently fails and single-color filtering (`s.find()`) latches onto background textures. Version `v6` integrates the `Looks` appearance tracker (`OURS_LOOKS = True`), converting Coach `OBJECTS:` bounding boxes into discriminative 3D color histograms combined with multi-orientation template matching (`s.see` and `s.all`).
- **Blind single-frame controller generation**: Coach writes Python `control(s)` functions without execution feedback, producing runtime errors or empty object queries. Version `v6` adds a third asynchronous inference stream, `LabWorker` (`LAB_ON = True`, SGLang `MAXREQ = 4`, `MAMBA_CACHE = 32`), backed by an isolated `lab_worker.py` subprocess that analyzes and replays candidate controllers over the most recent $30$ s recording whenever score stalls for at least $25.0$ s.
- **Multi-thread synchronization races and edge failures**: Running Actor, Coach, and Lab asynchronously introduces four failure modes: (i) a delayed Coach reply overwrites or disables a Lab-verified controller; (ii) Lab triggers repeatedly on games where score cannot be parsed (`SCORE: ?`); (iii) a delayed Coach click in `MODE: turns` toggles off a tile that Fast Actor already clicked (`Turn-Race`); and (iv) `A-B-A-B` alternating loops on frozen screens or stale menu notes persisting after entering gameplay. Version `v6` resolves these with ownership protection (`LAB_PROTECT_S = 12.0`), adaptive Lab cooldowns, `OURS_SAFE_CTL_SWAP`, `OURS_TURN_RACE`, and `OURS_MENU_RECOVERY`.
- **Targeted micro-fixes in `v6.1`**: After `v6` reached `0.389` Public LB, `v6.1` fixed four remaining action-pipeline defects: (i) the 5 Hz controller cancelling its own scheduled key or button presses inside a running `sequence` (`OURS_CTL_PENDING_PRESS`); (ii) queued `turn_ops` clicking stale coordinates onto a newly transitioned screen after `BIG_CHANGE` (`OURS_TURN_SCENE_GUARD`); (iii) `Lab._round` rolling back conversation history only on exception or epoch cancellation rather than truncating valid replay feedback; and (iv) tightening `TURN_SETTLE_MAX_S` from $3.0$ s to $2.5$ s for faster turn-based cadence.

## 2. Mathematical Formulation and System Architecture

### 2.1. Overall Architecture and Control Flow

```mermaid
flowchart LR
    OBS["Observation (20 FPS, 200ms grid)"] --> DISP["Dispatch (USE_SOLVERS)"]
    DISP -->|"4 sample games"| SOLV["Pixel Solvers (4 scripts)"]
    DISP -->|"Hidden games"| START["StartStepAgent (OURS_START_CAP)"]
    START -->|"Title screen"| PROBE["Menu Probe"]
    START -->|"In game"| V6["QwenAgent v6 / v6.1"]
    V6 --> CTL["Controller 5 Hz (Looks + Pending-Press)"]
    V6 --> TURN["Turn Mode (Turn-Race + Scene Guard)"]
    V6 --> ACT["Fast Actor (Slot 1, 0.25s)"]
    V6 --> COACH["Async Coach (Slot 2, 64k ctx)"]
    V6 --> LAB["Async LabWorker (Slot 3, lab_worker.py)"]
    COACH -->|"OBJECTS + CODE (Safe Swap)"| CTL
    LAB -->|"Replay OK + LAB_PROTECT_S=12s"| CTL
```

### 2.2. `Looks` Appearance Tracker (`s.see` and `s.all`)

After cropping to the active playfield (`fbox`), each frame is downscaled using box averaging (`BOX`) so its longest side does not exceed $L_{\mathrm{side}} = 400$ px (`LOOK_SIDE`). Given a normalized bounding box $(x, y, w, h)$ on the $[0, 999]$ grid from Coach or Lab, `Look` converts it to pixel coordinates $(x_0, y_0, W_b, H_b)$ subject to minimum dimension $L_{\min} = 6$ px (`LOOK_MIN`) and maximum relative extent $L_{\max} = 0.45$ (`LOOK_MAX`) of image dimensions.

**3D Discriminative Color Histogram**: Every RGB pixel is quantized into $16 \times 16 \times 16$ bins via $q_c = \lfloor I_c / 16 \rfloor$ ($c \in \{R, G, B\}$). The count histogram $h \in \mathbb{R}^{16 \times 16 \times 16}$ is smoothed sequentially along all three color axes with the discrete kernel $\left[\frac{1}{4}, \frac{2}{4}, \frac{1}{4}\right]$ to absorb JPEG compression artifacts. Let $B$ denote the pixel set inside the box, $O \subseteq B$ the foreground subset (excluding static pixels when at least $\max(8, 0.25\lvert B\rvert)$ dynamic pixels exist inside $B$), and $R_{\mathrm{near}}$ the surrounding ring padded by $m = \max(4, \lfloor W_b/2 \rfloor, \lfloor H_b/2 \rfloor)$. Given normalized histograms $\hat{h}_{\mathrm{in}}$, $\hat{h}_{\mathrm{out}}$, and $\hat{h}_{\mathrm{ring}}$, local prominence $S_{\mathrm{out}}$ (`stands_out`) and the color discriminability lookup table $L(b)$ (`LUT`) are defined as:

$$
S_{\mathrm{out}} = 1 - \sum_{b \in \{0,\dots,15\}^3} \min\left(\hat{h}_{\mathrm{in}}(b),\, \hat{h}_{\mathrm{ring}}(b)\right)
$$

$$
L(b) = \frac{\hat{h}_{\mathrm{in}}(b)}{\hat{h}_{\mathrm{in}}(b) + 4.0\,\hat{h}_{\mathrm{out}}(b) + 10^{-6}}
$$

If $S_{\mathrm{out}} < \tau_{\mathrm{out}} = 0.15$ (`LOOK_OUT`), the box is rejected as background (`'empty'`). On each incoming frame of size $(H, W)$, the pixel probability map $p(u, v) = L(q(u, v))$ (zeroed on the static mask for moving objects) is averaged over $W_b \times H_b$ windows in $O(HW)$ time via a 2D integral image, producing a color score normalized against the initial reference response $r_{\mathrm{ref}} = \max(10^{-6}, C_0(x_c, y_c))$:

$$
C(x, y) = \frac{1}{W_b H_b} \sum_{(u,v) \in \mathrm{Box}(x, y)} p(u, v), \qquad s_{\mathrm{col}}(x, y) = \min\left(1.0,\, \frac{C(x, y)}{r_{\mathrm{ref}}}\right)
$$

**Spatial Continuity Leash and Multi-Orientation Template Matching**: For single-target queries (`s.see`), if the object was last detected $\Delta t_{\mathrm{gone}} < 3.0$ s ago at $(x_{\mathrm{prev}}, y_{\mathrm{prev}})$, a normalized distance penalty is applied:

$$
s(x, y) = s_{\mathrm{col}}(x, y) - \lambda \min\left(1.0,\, \frac{1}{0.3}\sqrt{\left(\frac{x - x_{\mathrm{prev}}}{W}\right)^2 + \left(\frac{y - y_{\mathrm{prev}}}{H}\right)^2}\right)
$$

where $(\lambda, \tau_{\mathrm{keep}}) = (0.5, 0.38)$ for $\Delta t_{\mathrm{gone}} < 1.0$ s and $(0.25, 0.50)$ for $\Delta t_{\mathrm{gone}} \ge 1.0$ s (while `s.all` disables the leash with `near = None` and uses $\tau_{\mathrm{keep}} = 0.50$, i.e., `LOOK_KEEP`). The template set $\mathcal{T}$ consists of the original `patch`, its horizontal flip `patch[:, ::-1]`, and when `LOOK_ROT = True` with aspect ratio $0.5 < W_b / H_b < 2$, three $90^\circ$ rotations ($k \in \{1, 3, 2\}$, resized back to $(W_b, H_b)$ when needed). For each local peak above $0.8\,\tau_{\mathrm{keep}}$ after non-maximum suppression with radii $r_x = \max(2, \lfloor 2W_b/3 \rfloor)$ and $r_y = \max(2, \lfloor 2H_b/3 \rfloor)$, `Look._pattern` computes normalized cross-correlation (`TM_CCOEFF_NORMED`) over a search region $\Omega$ padded by $m_p = 3 + \lfloor \max(W_b, H_b)/3 \rfloor$ and combines the scores:

$$
t^* = \max_{T \in \mathcal{T}} \max_{(p_x, p_y) \in \Omega} \mathrm{NCC}(\Omega, T)(p_x, p_y), \qquad v = 0.6\,s(x, y) + 0.4\,t^*
$$

If $t^* > 0.6$, the detection center snaps to the template peak $(t_x^*, t_y^*)$. Candidates are kept when $v \ge \tau_{\mathrm{keep}}$ and separated from already accepted detections by more than $W_b/2$ horizontally or $H_b/2$ vertically.

### 2.3. Spatial and Intensity Criterion for `Turn-Race` (`_turn_already_played`)

In turn-based games, Coach plans asynchronously from snapshot $S_{\mathrm{plan}}$ captured at request time $t_{\mathrm{plan}}$. While Coach is running, Fast Actor may click a toggle tile; if Coach later returns the same click under `MODE: turns`, the agent reverses its own selection. The `OURS_TURN_RACE` guard suppresses a delayed Coach command when Coach proposes a single `click` at $(x, y)$ on $[0, 999]$ and the latest completed action after $t_{\mathrm{plan}}$ is a single Actor `click` (`source == 'act'`) using the same mouse button at $(u, v)$ within Euclidean radius $14$:

$$
(x - u)^2 + (y - v)^2 \le 14^2
$$

Coordinates $(x, y)$ within crop $(l, t, r, b)$ of the full frame $(W, H)$ map to the downsampled $96 \times 54$ comparison buffers (`prev_small` and `plan_view`) via:

$$
c_x = \left\lfloor \frac{\left(l + (r - l)\cdot x / 1000\right)\cdot 96}{W} \right\rfloor, \qquad c_y = \left\lfloor \frac{\left(t + (b - t)\cdot y / 1000\right)\cdot 54}{H} \right\rfloor
$$

Let $D = \lvert S_{\mathrm{prev}} - S_{\mathrm{plan}} \rvert$ be the absolute frame difference map and let $P$ be the local patch of size up to $5 \times 5$ centered at $(c_x, c_y)$ (spanning rows $\max(0, c_y - 2)$ through $c_y + 2$ and columns $\max(0, c_x - 2)$ through $c_x + 2$). The click is treated as already executed and dropped (`turn_ops = None`, `turn_until = last_elapsed`) when both local pixel count and relative contrast exceed their thresholds:

$$
\sum_{(i,j) \in P} \mathbb{I}(P_{i,j} > 0.12) \ge 4 \quad \land \quad \bar{P} > 0.06 + 3\bar{D}
$$

The relative contrast term $\bar{P} > 0.06 + 3\bar{D}$ prevents full-screen transitions or ambient HUD flicker from triggering false suppression.

### 2.4. Adaptive Cooldown and Coach/Lab Ownership Protocol

Triggering a new Lab round in `_lab_due(t)` requires all of the following: not in `turn_hold`, non-empty `notes`, not on a menu screen, recording buffer length $\lvert \mathcal{R}_{\mathrm{lab}} \rvert \ge 25$ (`LAB_MIN_FRAMES`, buffer capacity `LAB_REC = 150`, equivalent to $30$ s at $5$ Hz), elapsed time since the previous round $t - t_{\mathrm{lab}} \ge 5.0$ s (`LAB_GAP_S`), score stalled for $t - t_{\mathrm{rise}} \ge 25.0$ s (`LAB_STALL_S`), and $t \ge t_{\mathrm{next}}$ (`lab_next_ok`).

Instead of the fixed $5.0$ s gap in upstream B20 (which causes continuous thrashing on `SCORE: ?` games), `v6` sets the next eligible time $t_{\mathrm{next}}$ according to the round outcome at time $t$ and the consecutive empty, errored, or refused streak $k_{\mathrm{empty}}$ (`lab_empty_streak`):

$$
t_{\mathrm{next}} = \begin{cases}
t + 15.0 & \text{if a controller is installed or kept,} \\
t + 20.0 & \text{if stale, expired, empty, errored, or refused with } k_{\mathrm{empty}} < 2, \\
t + 30.0 & \text{if empty, errored, or refused with } k_{\mathrm{empty}} \ge 2.
\end{cases}
$$

These three tiers correspond to `LAB_INSTALL_GAP_S = 15.0`, `LAB_EMPTY_GAP_S = 20.0`, and `LAB_EMPTY_GAP_LONG_S = 30.0` (stale completions and expired `lab_hold` entries wait `20.0` s without incrementing $k_{\mathrm{empty}}$). The counter $k_{\mathrm{empty}}$ resets to $0$ upon a successful install, a score increase ($v_{\mathrm{score}} > v_{\mathrm{prev}}$), or a recording clear triggered by a crop change or a frame gap exceeding $3.0$ s.

Two symmetric guards prevent overwrite races between Coach and Lab:

1. **Protecting Lab controllers and `Looks` boxes from Coach**: When a Coach request sent at $t_{\mathrm{req}}$ arrives at $t_{\mathrm{now}}$, if the active controller has `ctl_owner == 'lab'` and satisfies

$$
t_{\mathrm{req}} < t_{\mathrm{inst}} \quad \lor \quad \left(t_{\mathrm{now}} - t_{\mathrm{inst}} < \tau_{\mathrm{prot}}\right)
$$

where $t_{\mathrm{inst}}$ is `lab_installed_t` and $\tau_{\mathrm{prot}} = 12.0$ s (`LAB_PROTECT_S`), then any Coach `CODE:` directive other than `CODE: keep` is ignored and logged in `lab_ctl_protected`. Likewise, if $t_{\mathrm{req}} < t_{\mathrm{looks}}$ (`lab_looks_t`), stale Coach `OBJECTS:` boxes cannot overwrite Lab-validated boxes (`lab_looks_protected`).
2. **Protecting new Coach controllers from Lab**: If Coach installed a new controller while Lab was running (`c.src != src0`), Lab's candidate waits in `lab_hold` for up to $30.0$ s and yields at least `LAB_SETTLE_S = 12.0` s; if Coach's controller scores during this window, Lab discards its candidate (`lab_scoring`).

### 2.5. Pending-Press Horizon `_pending_press` in v6.1

In the $5$ Hz controller loop, if `control(s)` emits a multi-step `sequence` (such as `hold d 300; tap Space`), the next tick $0.2$ s later can overwrite the sequence before the second step presses its key. In `v6.1`, `_pending_press(obs, t)` inspects the active program $\mathcal{P}$ (`obs.program`) whenever it belongs to the controller's latest emission (`run_entry['t'] == ctl.last_t`), has positive remaining time (`program_left_s > 0`), and was not dropped. With emission start time $t_0 = t_{\mathrm{until}} - \Delta t_{\mathrm{commit}}$, frame rate $r_{\mathrm{fps}}$ (default $20$), and current frame index $f$, the $0.6$ s protection horizon in frames is:

$$
R = \mathrm{round}\left((t_0 + 0.6 - t)\cdot r_{\mathrm{fps}}\right)
$$

If $R > 0$ and any upcoming step $s_j \in \mathcal{P}[1:]$ has start frame $\le f + R$ and introduces at least one new key or mouse button outside the currently held set $H$,

$$
\left(K(s_j) \setminus K(H)\right) \cup \left(B(s_j) \setminus B(H)\right) \neq \emptyset,
$$

then `_ctl_step` immediately returns `Action('skip')` so the scheduled press fires while plain holds and release-only steps remain immediately interruptible.

## 3. Implementation Details and v6.1 Refinements

### 3.1. Feature Flags and Key Parameters

Every mechanism in [gga-v6-hybrid-looks-lab.ipynb](gga-v6-hybrid-looks-lab.ipynb) sits behind an explicit boolean flag or constant and is deterministically assembled from the pinned B20 base by [build_v6_notebook.py](build_v6_notebook.py):

| Flag / Parameter | Default | Version | Technical Role and Runtime Behavior |
|---|---:|---|---|
| `USE_SOLVERS` | `True` | v6 | Routes the $4$ public sample games to pixel solvers via `solvers/dispatch.py`; routes $100\%$ of hidden games through `StartStepAgent(QwenAgent)`. |
| `OURS_FIELDS` | `True` | v6 (B2) | Rescues Coach fields written in lowercase or wrapped in Markdown bold (such as `**mode**:`). |
| `OURS_DIGIT_KEYS` | `True` | v6 (B2) | Parses digit keys after `tap` or `hold` properly (for example `tap 4 2` emits two `Digit4` taps rather than consuming `4` as the repeat count). |
| `OURS_CTL_RESUME` | `True` | v6 (B2) | Caches a thumbnail before stopping on `delta > BIG_CHANGE` ($0.22$) and resumes the controller if the playfield returns after transient flashes. |
| `OURS_CTL_QUIET` | `True` | v6 (B2) | Raises the silence limit when a controller returns `''` (keep current action) from $5.0$ s to $15.0$ s. |
| `OURS_REFLECT` | `True` | v6 (B2) | Retains up to $3$ recent `REFLECT: cause; change` notes across episodes and retries. |
| `OURS_START_CAP` | `True` | v6 (B2) | Caps `StartStepAgent` menu probing ($0.8$ s / $2$ tries once an effective key is found, or $2.2$ s / $5$ tries, hard cap $6.0$ s). |
| `OURS_STALL_FRAME` | `True` | v6 (B2) | Attaches an extra frame when the screen is frozen (`frozen >= 2`) or looping so Actor can inspect the stall. |
| `OURS_LOOKS` | `True` | v6 (B19) | Enables the `Looks` appearance tracker (`MAX = 8` objects, exposing `s.see` and `s.all` to controllers). |
| `LAB_ON` / `LAB_LOOKS` | `True` / `True` | v6 (B20) | Enables `LabWorker` (up to `LAB_STEPS = 5` turns/round, `LAB_THINK = 800`, `LAB_OUT = 1600`, conversation trim at `LAB_TRIM_AT = 26000` tokens) with `Looks` box verification. |
| `LAB_PROTECT_S` | `12.0` s | v6 | Protects a Lab-installed controller from Coach overwrites or `CODE: none` directives. |
| `OURS_SAFE_CTL_SWAP` | `True` | v6 | Fails `ctl_trial` on the first error and runs a live call on `ctl_vnow` before replacing an active controller; failures leave the existing controller running. |
| `OURS_TURN_RACE` | `True` | v6 | Suppresses a delayed Coach toggle click when Actor already clicked the same location (radius $\le 14$ and $5 \times 5$ patch passing the contrast criterion). |
| `OURS_MENU_RECOVERY` | `True` | v6 | Wipes stale menu `notes` on `BIG_CHANGE`, detects frozen `A-B-A-B` loops (`frozen >= 3`, variation below `FROZEN_EPS = 0.004`), and tries fallback keys (`tap Enter`, `tap Space`, `tap ArrowDown; tap Enter`) after $3$ failed menu actions. |
| `OURS_CTL_PENDING_PRESS` | `True` | **v6.1** | Protects scheduled key or button presses within $\le 0.6$ s in the controller's running `sequence`. |
| `OURS_TURN_SCENE_GUARD` | `True` | **v6.1** | Drops queued `turn_ops` (`turn_ops = None`, `turn_until = el`) immediately on `delta > BIG_CHANGE` so old coordinates never click a new screen. |
| `TURN_SETTLE_MAX_S` | `2.5` s | **v6.1** | Tightens maximum post-move settle wait in turn mode from $3.0$ s to $2.5$ s (keeping `TURN_SETTLE_S = 0.8` s). |
| `Lab._round` rollback | Exception-only | **v6.1** | Deletes appended messages from `msg_len` in `finally` only when `completed == False` (exception or game epoch change), preserving final replay feedback on normal completion. |

Additionally, `LabWorker` in `v6` uses a `threading.Lock` and a non-blocking `stop_if_idle()` method for the main step thread, pairs epoch-based cancellation (`cancel_for_new_game`) with worker cleanup, and wraps `fut.result()` in `try/except` to reset `lab_convo` if the inference backend raises an exception.

### 3.2. SGLang Serving Configuration (`MAXREQ = 4`)

To serve all three inference streams (Fast Actor, Async Coach, and LabWorker) plus one spare slot without head-of-line queuing, `CFG` in [gga-v6-hybrid-looks-lab.ipynb](gga-v6-hybrid-looks-lab.ipynb) and [kernel-metadata.json](kernel-metadata.json) configures SGLang as follows:

- **Model and speculative decoding**: `intel-qwen3.8-flash-next-w4a16-autoround` paired with the MTP drafter `albucino-qwen3-8-flash-next-drafter` (`SPEC = True`, `SPEC_STEPS = 3`, `FRSPEC = True`), prebuilt SM120 binary cache from `ozertuu/gga-0-414-sglang-cache-builder`, and offline wheel dependencies from `dfranzen/pennyroyal-v253`.
- **Memory and concurrency parameters**: `CTX = 65536`, `MEMFRAC = 0.94`, `MAXREQ = 4`, `CUDAGRAPH_MAXBS = 4`, `MAMBA_CACHE = 32` ($8$ Mamba slots per request $\times$ $4$ requests), `CHUNK = 8192`, `MAX_PREFILL = 16384`, `KVDTYPE = "fp8_e4m3"`, `SSM_DTYPE = "bfloat16"`, `MAMBA_RADIX = "extra_buffer"`, and `GDN_MTP_CACHE_MODE = "none"`.
- **Startup budget**: `SERVE_AT_S = 13.5 * 60` ($810$ s, inside Kaggle's $15$-minute hard cap). After `MAXREQ = 4` was smoke-tested on GPU during the initial `v6` commit (`FULL_COMMIT = True`), `v6.1` switched to `FULL_COMMIT = False` for fast commits while still launching the full SGLang server whenever `RERUN = True`.

### 3.3. Offline Unit Test Suite

Verification covers two automated layers:

1. **8 embedded notebook unit tests (`_run_v6_unit_tests`)**, executed automatically when `not RERUN`: (1) `OURS_DIGIT_KEYS` parsing; (2) Markdown field rescue and `REFLECT` storage; (3) `Looks` learning and moving-target tracking; (4) real `lab_worker.py` subprocess `analyze`, `replay`, and live `TimeoutError` enforcement (`np.linalg.svd` with $0.05$ s timeout) followed by respawn on a fresh PID; (5) `OURS_SAFE_CTL_SWAP`, `LAB_PROTECT_S = 12.0` ownership guard, `CODE: keep` renewal, and adaptive cooldown on `SCORE: ?` games; (6) `Turn-Race` crop coordinate mapping, `source = 'act'` tagging, and `reset_game`; (7) frozen `A-B-A-B` loop detection and `menu_alternative`; (8) `Dispatch` routing alongside `v6.1` `_pending_press` verification.
2. **Extended offline suite in [test_v6_offline.py](test_v6_offline.py)**: Validates red-green flag toggles for `OURS_SAFE_CTL_SWAP`, `OURS_DIGIT_KEYS`, `OURS_MENU_RECOVERY`, `OURS_TURN_RACE`, `OURS_CTL_PENDING_PRESS`, and `OURS_TURN_SCENE_GUARD`, checks stepped cooldown backoff from `20.0` s to `30.0` s, verifies `lab_convo` reset on `fut.result()` exceptions, and tests scene transitions from sample games to hidden games through `Agent.step()`.

## 4. Experimental Results, Variance Analysis, and Limitations

### 4.1. Summary of Measured Results

| Version | Core Configuration | Kaggle Verification (`NvidiaRtxPro6000`) | Public LB |
|---|---|---|---:|
| `v5` | Pure Generalist Qwen3.8 (`ozertuu` stack, no sample solvers) | Fast commit $29$ s (`FULL_COMMIT = False`) | `0.189` |
| `v6` | Hybrid B20+: 4 Solvers + B2 + `Looks` + `LabWorker` (`MAXREQ = 4`, `MAMBA_CACHE = 32`) + sync guards | Full SGLang smoke $363$ s (`FULL_COMMIT = True`), $8/8$ tests passed, live Actor + Coach healthy, peak decode **$229$ tok/s** | `0.389` |
| `v6.1` | `v6` + `OURS_CTL_PENDING_PRESS` + `OURS_TURN_SCENE_GUARD` + exception-only `Lab._round` rollback + `TURN_SETTLE_MAX_S = 2.5` | Fast commit $29$ s (`FULL_COMMIT = False`), $8/8$ v6.1 tests passed on Kaggle | **`0.410`** |
| `v6.2` | `v6.1` + `OURS_CTL_UNLABELLED` + `OURS_CTL_RESUME_T` + `OURS_MELEE_PULSE` + `OURS_CTL_NP_CV2` (read-only `np`/`cv2`/`s.arr` in live and `lab_worker.py` sandbox) | Fast commit $23$ s (`FULL_COMMIT = False`), $11/11$ v6.2 tests passed on Kaggle (v4) | *ready to submit* |

### 4.2. Interpreting the `0.389` to `0.410` Jump and Variance Caveat

Relative to the B2 community mean (`0.362`), both `v6` (`0.389`, roughly $+1.4\sigma$) and `v6.1` (`0.410`, roughly $+2.4\sigma$) sit in the upper tail of the empirical distribution, with `v6.1` crossing the $0.40$ target. Mechanistically, the $+0.021$ gain from `v6` to `v6.1` aligns with concrete bug fixes: `OURS_CTL_PENDING_PRESS` stops the $5$ Hz controller from cancelling its own scheduled presses, `OURS_TURN_SCENE_GUARD` eliminates orphaned clicks across scene transitions, and `TURN_SETTLE_MAX_S = 2.5` increases move throughput on lightly animated turn-based boards.

From an empirical statistics standpoint, however, **the $+0.021$ difference cannot be attributed solely to the four `v6.1` patches**. Given $\sigma \approx 0.020$ across the $16$-game Public LB suite, the standard deviation of the difference between two single runs is $\sqrt{2}\,\sigma \approx 0.028$. A $+0.021$ shift is therefore only $0.74\sqrt{2}\,\sigma$ (roughly $1.05\sigma$ of a single run) and sits well inside normal evaluation noise. The `0.410` score should be read as positive empirical evidence backed by targeted unit tests rather than standalone statistical proof without repeated evaluations.

### 4.3. Limitations of `LabWorker` under `MAXREQ = 4` and Motivation for v7.0

Although `v6.1` reached `0.410` Public LB and ran stably, deeper analysis exposes two structural trade-offs in keeping `LabWorker` enabled under `MAXREQ = 4` and `MAMBA_CACHE = 32`:

1. **GPU contention and reduced KV-cache headroom**: Doubling concurrency from `MAXREQ = 2` (`MAMBA_CACHE = 16`) to `MAXREQ = 4` (`MAMBA_CACHE = 32`) reserves additional Mamba state memory and splits prefill and decode bandwidth whenever a Lab round (up to $5$ turns, opening with $2$ images and an $800 + 1600$ token budget per turn) runs concurrently with Fast Actor and Coach on stalled real-time games. This contention inflates Fast Actor tail latency precisely during tight reaction windows.
2. **Opportunity cost against the `Looks`-only branch (`B19`)**: Multi-run community benchmarks and a $10$-game open evaluation suite show that `B19` (retaining `Looks`, dropping `LabWorker`, and running `MAXREQ = 2` with `MAMBA_CACHE = 16`) averages $0.380$ across $12$ LB evaluations and wins $7/0/3$ on the open suite versus $3/0/7$ for `B20` with `Lab`.

These GPU contention costs motivated **v7.0 (`notebooks/v7-b19-plus/`)** (`B19` without `LabWorker`, `MAXREQ = 2`), which scored **`0.355`** on Public LB (`-0.055` vs `v6.1`). Because our hardened `LabWorker` (adaptive `15/20/30` s backoff + `LAB_PROTECT_S = 12.0` s) appears to avoid raw B20's thrashing failure mode, **`v6.2`** returns to the `v6.1` (`0.410`) backbone and adds four low-risk, flag-gated upgrades verified by $11$ embedded unit tests and red-green checks in [test_v6_offline.py](test_v6_offline.py):

1. `OURS_CTL_UNLABELLED`: Recovers a single unambiguous `def control(s)` block when Coach omits `CODE:` in live mode, while still enforcing `LAB_PROTECT_S` and `OURS_SAFE_CTL_SWAP`.
2. `OURS_CTL_RESUME_T`: Anchors the quiet-watchdog timer to `resume_t` on pause-to-active transitions (`CODE: keep` and `OURS_CTL_RESUME` hit-flash recovery) without extending on active renewals.
3. `OURS_MELEE_PULSE`: Releases held melee attack inputs after $100$ ms while keeping directional movement on edge-triggered fighter games (excluding ammo, stamina, and charge games).
4. `OURS_CTL_NP_CV2`: Exposes read-only `np` and `cv2` module proxies (blocking file, GUI, and device I/O) plus read-only `s.arr` and `s.prev_arr` RGB views identically inside live `ctl_compile` and `lab_worker.py` replay, and appends a one-line capability note to `SYSTEM_LAB` without modifying Coach prompts.
