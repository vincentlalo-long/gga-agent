# Version v7.0: Hybrid B19+ (LabWorker Removal and Six Trajectory-Verified Patches)

Technical documentation for the **v7.0 (`v7-b19-plus`, Hybrid B19+)** branch of the generalist agent targeting the Kaggle Generalist Gaming Agent (GGA) benchmark. This release reverts to the clean **B19** serving backbone (`Looks` without `LabWorker`, SGLang configured with `MAXREQ=2`, `CUDAGRAPH_MAXBS=2`, `MAMBA_CACHE=16`), preserves all five production guards validated in `v6.1` (`0.410` Public LB), integrates six new runtime mechanisms derived from trajectory failure analysis, and fixes `ctl_trial` to fail fast on the first frame error.

The deterministic notebook builder lives in [build_v7_notebook.py](build_v7_notebook.py), the offline end-to-end and red-green test suite in [test_v7_offline.py](test_v7_offline.py), the Kaggle push metadata in [kernel-metadata.json](kernel-metadata.json), and the compiled notebook artifact in [gga-v7-b19-plus.ipynb](gga-v7-b19-plus.ipynb).

## 1. Problem Statement and Empirical Basis for Removing LabWorker

### 1.1. GPU Contention and State-Cache Fragmentation in v6.1 (B20 + Lab)

In `v6` (`0.389` Public LB) and `v6.1` (`0.410` Public LB), the agent ran on the B20 architecture with three concurrent inference streams sharing a single Nvidia RTX Pro 6000 GPU: Fast Actor, Background Coach, and `LabWorker`, which required SGLang serving with `MAXREQ=4`. Although `LabWorker` aimed to validate controller revisions offline, controlled head-to-head evidence from the `goodpjw2008` benchmark series indicates that resource contention outweighs its benefit:

| Backbone | SGLang Serving Config | Public LB and 10-Game Head-to-Head Results | Resource Profile |
|---|---|---|---|
| **B19 (`Looks`, no `Lab`)** | `MAXREQ=2`, `CUDAGRAPH_MAXBS=2`, `MAMBA_CACHE=16` | `0.380` mean across 12 Public LB reads; **7 wins / 0 draws / 3 losses (7/0/3)** on 10 open jam games | Full KV-cache headroom and 8 Mamba state slots per active request dedicated to Actor and Coach |
| **B20 (`Looks + Lab`)** | `MAXREQ=4`, third concurrent stream (`LabWorker`) | **3 wins / 0 draws / 7 losses (3/0/7)** on the same 10 open jam games; geometric mean score ratio **`0.71`** relative to B19 | Third background stream increases Fast Actor tail latency and splits SSM/KV state capacity |

On the hybrid Mamba/Transformer serving stack (`intel-qwen3.8-flash-next-w4a16-autoround` paired with the MTP drafter `albucino-qwen3-8-flash-next-drafter`), lowering `MAXREQ` from `4` to `2` while keeping `MAMBA_CACHE=16` and `CUDAGRAPH_MAXBS=2` allocates `8` Mamba state slots to each of the two online streams (reactive Fast Actor and asynchronous Background Coach). This prevents background experiment jobs from stalling the 0.2 s Actor loop during real-time gameplay.

### 1.2. Residual Trajectory Failure Modes After v6.1

Trajectory inspection on GGA runs isolated six discrete failure modes across the Coach/Controller interface and the input-mapping layer:

1. **Dropped controllers when Coach omits the `CODE:` label**: Coach occasionally emits a valid `def control(s):` block under `MODE: live` without a `CODE:` prefix, causing `_ctl_advice` to discard usable code.
2. **Premature quiet-watchdog termination after controller resume**: When a controller pauses (for example during a transient screen flash or Coach handoff) and later resumes via `CODE: keep` or `OURS_CTL_RESUME`, its stored `last_t` timestamp can already be older than 15 s. As soon as `control(s)` returns `''` to wait for an event, the watchdog evaluates `el - max(t0, last_t) > 15.0` and kills the newly resumed controller.
3. **Input-contract violations on single-modality games**: On games restricted to keyboard only, mouse only, or `Space` only, mixed commands such as `hold d+Mouse 500 500` include illegal components that cause rejected inputs or wrong behavior. Dropping the entire command, however, discards the legal movement paired with it.
4. **Stuck melee attacks when holding attack keys**: In edge-triggered brawlers and fighting games, a controller emitting `hold d+j` continuously holds the attack key `j` (or left mouse button), firing only a single initial strike instead of repeating attacks while moving.
5. **Excessive turn-settle wait on lightly animated boards**: In `MODE: turns`, subtle background or HUD animation produces per-frame activity in the interval $[\varepsilon_{\mathrm{frozen}}, \varepsilon_{\mathrm{live}}) = [0.004, 0.008)$, corresponding to `FROZEN_EPS` and `TURN_LIVE_EPS`. Because `turn_still` never reaches `3`, the agent waits the full `TURN_SETTLE_MAX_S = 3.0 s` cap on every turn even after gameplay has settled.
6. **Stale directional labels in `CtlTracker` / `s.me()`**: Prior to `v7.0`, the player-tracking module fed the raw command string `ran['cmd']` unchanged across a 2.0 s window from dispatch. For multi-step direction-reversing programs (such as `hold a 200; hold d 200; hold a 200`), every frame in that window received the same static label, degrading `s.me()` localization accuracy.

In addition to these six mechanisms, `v7.0` fixes `ctl_trial` to return immediately on the first sample frame that raises an error (`if error: return error`), instead of resetting `shadow` and potentially masking an earlier failure when subsequent frames execute cleanly.

## 2. Mathematical Formulation and Architecture

### 2.1. Hybrid B19+ Processing Pipeline

```mermaid
flowchart LR
    Obs["Observation (frame, el, info)"] --> Init["Per-game init: Contract and MeleePulse"]
    Init --> Route{"Active mode?"}
    Route -->|"Sample game (USE_SOLVERS)"| Solvers["4 Scripted Solvers"]
    Route -->|"CTL active"| Ctl["CtlStep: PendingPress, ResumeT, MeleePulse"]
    Route -->|"Turns mode"| Turn["TurnMode: TurnRace, SceneGuard, CalmSettle"]
    Route -->|"Live or Unstick"| Actor["Fast Actor (MAXREQ=2) and MenuRecovery"]
    Obs -->|"Async (MAXREQ=2)"| Coach["Background Coach (Looks, No Lab)"]
    Coach -->|"CODE or Unlabelled AST"| Swap["ctl_compile, ctl_trial, SafeCtlSwap"]
    Swap --> Ctl
    Ctl --> Filter["strict_contract_ops and Compiler"]
    Turn --> Filter
    Actor --> Filter
    Filter -->|"motion_steps and [t_obs, el]"| Window["movement_window to CtlTracker / s.me()"]
    Filter --> Out["Action (sequence or skip)"]
```

### 2.2. Exact Movement-Window Overlap Integral (`OURS_MOTION_WINDOW`)

When `Compiler.compile` compiles an action program into timed steps, `v7.0` records the sequence of pairs $(d_i, K_i)$ in `motion_steps`, where $d_i \ge 0$ (in milliseconds) is the duration of step $i$ and $K_i$ is its active key set. Define local step boundaries $s_i = \sum_{j < i} d_j$ and $e_i = s_i + d_i$ relative to the actual execution start time $t_{\mathrm{start}}$ (`entry['started']`, stamped only when the action is not refused and `receipt['dropped']` is false).

For two consecutive observation timestamps $[t_{\mathrm{obs}}, t]$ (`observed_from` and `el`, in seconds), the overlap window in milliseconds is:

$$
t_{\mathrm{lo}} = 1000\,(t_{\mathrm{obs}} - t_{\mathrm{start}}), \qquad t_{\mathrm{hi}} = 1000\,(t - t_{\mathrm{start}})
$$

Let $\mathbf{u}_i = \phi(K_i) \in \mathbb{R}^2$ denote the normalized movement direction vector computed by `ctl_keys_dir` on the $0$ to $999$ coordinate grid (downward $y$-axis; opposing keys cancel; $\mathbf{0}$ when no directional keys are held). The expected displacement vector integrated over $[t_{\mathrm{lo}}, t_{\mathrm{hi}}]$ is:

$$
\mathbf{v} = (v_x, v_y) = \sum_{i} \max\bigl(0,\; \min(e_i, t_{\mathrm{hi}}) - \max(s_i, t_{\mathrm{lo}})\bigr)\,\mathbf{u}_i
$$

Let $p = \max(\lvert v_x \rvert, \lvert v_y \rvert)$ be the peak axis magnitude. If $p < 15\ \mathrm{ms}$, the observation window carries insufficient net directional signal (returning `None`, for instance when symmetric opposing holds cancel out). Otherwise, the active directional key set passed to `CtlTracker.update` consists of all signed axes exceeding the ratio threshold:

$$
\mathcal{A}(\mathbf{v}) = \bigl\{a \in \{+x, -x, +y, -y\} \;\mid\; v_a > 0.45\,p\bigr\}
$$

where $+x, -x, +y, -y$ map to `ArrowRight`, `ArrowLeft`, `ArrowDown`, and `ArrowUp`, respectively. The $0.45$ threshold preserves diagonal motion ($\cos 45^\circ \approx 0.707 > 0.45$) while filtering minor off-axis leakage from frame-timing quantization.

### 2.3. Adaptive Calm-Board Turn Settle (`OURS_CALM_TURN_SETTLE`)

In turn mode (`turn_hold = True`, no active controller), after executing a Coach move and waiting until the minimum deadline $t_{\mathrm{until}} = t_{\mathrm{send}} + \hat{\tau}_{\mathrm{lat}} + \tau_{\mathrm{prog}} + \tau_{\mathrm{settle}}$ (with $\tau_{\mathrm{settle}} = 0.8\ \mathrm{s}$), the agent monitors mean frame activity $a_k \in [0, 1]$ (`active`), frame delta $\Delta_k$ (`delta`), queued turn operations $Q_k$ (`turn_ops`), refused-action indicator $r_k \in \{0, 1\}$ (`refused`), and frozen-frame counter $s_k$ (`turn_still`) at step $k$.

The quiet-tail counter $q_k$ (`quiet_tail`) updates according to:

$$
q_k = \begin{cases}
0 & \text{if } Q_k \ne \varnothing \lor t_k < t_{\mathrm{until}} \lor \Delta_k > \Delta_{\mathrm{big}} \lor r_k = 1 \lor a_k \ge \varepsilon_{\mathrm{live}} \\
q_{k-1} + 1 & \text{if } Q_k = \varnothing \land t_k \ge t_{\mathrm{until}} \land \Delta_k \le \Delta_{\mathrm{big}} \land r_k = 0 \land a_k < \varepsilon_{\mathrm{live}}
\end{cases}
$$

with $\Delta_{\mathrm{big}} = 0.22$ (`BIG_CHANGE`) and $\varepsilon_{\mathrm{live}} = 0.008$ (`TURN_LIVE_EPS`). The trigger $P(t_k)$ for requesting the next Coach plan (`need_plan`) is:

$$
P(t_k) = \mathbb{I}\bigl[Q_k = \varnothing \land t_k \ge t_{\mathrm{until}}\bigr] \cdot \Bigl(\mathbb{I}\bigl[s_k \ge 3\bigr] \lor \mathbb{I}\bigl[t_k \ge t_{\mathrm{until}} + 3.0\bigr] \lor \mathbb{I}\bigl[q_k \ge 4 \land t_k \ge t_{\mathrm{until}} + 2.55\bigr]\Bigr)
$$

This three-way policy separates board regimes cleanly:
- On completely static boards ($a_k < \varepsilon_{\mathrm{frozen}} = 0.004$, `FROZEN_EPS`), the $s_k \ge 3$ branch exits early as before.
- On calm boards with mild idle animation ($a_k \in [0.004, 0.008)$), four consecutive calm observations settle early at $t_{\mathrm{until}} + 2.55\ \mathrm{s}$, saving $0.45\ \mathrm{s}$ per turn relative to the $3.0\ \mathrm{s}$ cap.
- On actively animating boards ($a_k \ge 0.008$), $q_k$ resets to $0$ and the full `TURN_SETTLE_MAX_S = 3.0 s` cap remains intact.

### 2.4. Renewal-Invariant Quiet Watchdog (`OURS_CTL_RESUME_T`)

For an active controller with creation timestamp $t_0$ (`t0`), last emitted command timestamp $t_{\mathrm{last}}$ (`last_t`), and resume timestamp $t_{\mathrm{resume}}$ (`resume_t`, initialized to $t_0$), quiet termination when `control(s)` returns `''` triggers when:

$$
\Delta t_{\mathrm{quiet}}(t) = t - \max(t_0, t_{\mathrm{last}}, t_{\mathrm{resume}}) > \tau_{\mathrm{quiet}}, \qquad \tau_{\mathrm{quiet}} = \begin{cases}
15.0\ \mathrm{s} & \text{if quiet extension is enabled} \\
5.0\ \mathrm{s} & \text{otherwise}
\end{cases}
$$

where quiet extension is governed by `OURS_CTL_QUIET`. Letting $m \in \{0, 1\}$ denote the controller active state (`ctl.on`), $t_{\mathrm{resume}}$ obeys renewal invariance:

$$
t_{\mathrm{resume}}^{(k+1)} = \begin{cases}
t & \text{if } (m = 0 \to m = 1) \text{ via keep, identical code, or auto-resume} \\
t_{\mathrm{resume}}^{(k)} & \text{if } (m = 1 \to m = 1) \text{ during active renewal}
\end{cases}
$$

This enforces two complementary invariants: (i) a controller woken after being paused for more than 15 s receives a full fresh 15 s quiet window, and (ii) a stalled live controller returning `''` indefinitely cannot extend its lifetime via periodic `CODE: keep` replies from Coach.

### 2.5. Melee Attack Pulse Decomposition (`OURS_MELEE_PULSE`)

The detector `melee_buttons(info)` activates only when the game description matches melee/fighting keywords and neither description nor controls mention resource or charge mechanics (`ammo`, `stamina`, `recharge`, `charge`, `energy`, `mana`, `durability`, or phrases matching `hold/keep/charge ... attack/smash/punch/strike`). When active, it extracts up to the fast and heavy attack key set $K_{\mathrm{atk}}$.

Inside `_ctl_step`, whenever a controller is active (`mode == 'ctl'`, `ctl.on`, $\Delta \le 0.22$, no `pending press`), `MeleePulse` tracks a hold action $s_{\mathrm{hold}}$ whose initial step satisfies $d_0 \ge 170\ \mathrm{ms}$ (with empty trailing steps) and records its timestamp $t_{\mathrm{hold}}$. If the held action includes an attack key from $K_{\mathrm{atk}}$ or the left mouse button `'left'`, uses only standard movement keys plus at most three non-attack base keys $K_{\mathrm{base}} = K \setminus K_{\mathrm{atk}}$ ($\lvert K_{\mathrm{base}} \rvert \le 3$), and satisfies both the hold window and cooldown bounds:

$$
t - t_{\mathrm{hold}} \le 1.24\ \mathrm{s} \qquad \land \qquad t - t_{\mathrm{last}} \ge 0.16\ \mathrm{s}
$$

then both the initial hold and subsequent `Action('skip')` frames in `(keep)` state are rewritten into a three-phase sequence:

$$
\bigl(K_{\mathrm{base}} \cup K_{\mathrm{atk}},\; B,\; 100\ \mathrm{ms}\bigr) \longrightarrow \bigl(K_{\mathrm{base}},\; \varnothing,\; 200\ \mathrm{ms}\bigr) \longrightarrow \bigl(\varnothing,\; \varnothing,\; 0\ \mathrm{ms}\bigr)
$$

The $(100\ \mathrm{ms}, 200\ \mathrm{ms}, 0\ \mathrm{ms})$ waveform creates an explicit falling edge on the attack input after 100 ms so edge-triggered combat registers repeated strikes, maintains uninterrupted directional movement via $K_{\mathrm{base}}$ for the next 200 ms, and releases cleanly at 0 ms.

### 2.6. Unlabelled Controller AST Recovery (`OURS_CTL_UNLABELLED`) and Input-Contract Projection (`OURS_INPUT_CONTRACT`)

- **AST gating in `ctl_reply_payload`**: If the Coach reply contains `CODE:`, existing parsing behavior is unchanged. Without `CODE:`, recovery runs only when `MODE:` is absent or appears exactly once with a real-time mode (`live`, `ctl`, or `real-time`), and is rejected whenever `MODE: turns` is present. If fenced code is used, there must be exactly one fence block (`len(fences) == 1` and `count('```') == 2`), no `def control(` definition outside the fence, and dedented body length satisfying $0 < L \le 2 L_{\max} = 6000$ characters (where $L_{\max} = 3000$ is `CTL_SRC_MAX`). Parsing with `ast.parse` must confirm exactly one top-level `FunctionDef` named `control` and exactly one `control` definition in total (including nested or `AsyncFunctionDef` nodes). Rescued code still passes through `ctl_compile`, `ctl_trial`, and `OURS_SAFE_CTL_SWAP`.
- **Legal-component preservation in `strict_contract_ops`**: `strict_control_contract(controls)` detects only explicit whole-game modality restrictions (`'space'`, `'keyboard'`, `'mouse'`) and disables itself (`''`) if the text includes exception clauses (`except`/`unless`) or conflicting modalities. Applied inside `_send` and `_turn_advice`, the filter strips forbidden components while keeping legal parts of mixed commands: under `'keyboard'`, `hold d+Mouse 500 500` narrows to `hold d` (`buttons=[], xy=None`); under `'mouse'`, a `hold` that retains only pointer coordinates `xy` after removing keyboard keys is converted into `move` rather than an unintended click, and `scroll` is kept only when the tool schema supports native scrolling.

## 3. Implementation Details and Feature Flags

### 3.1. SGLang Serving Configuration and Kaggle Metadata

From [gga-v7-b19-plus.ipynb](gga-v7-b19-plus.ipynb) (Cell 4) and [kernel-metadata.json](kernel-metadata.json):

| Parameter | Value in v7.0 | Purpose |
|---|---|---|
| Target model | `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` | AutoRound INT4 backbone serving Actor and Coach |
| Drafter model | `dfranzen/albucino-qwen3-8-flash-next-drafter` | MTP speculative decoding (`SPEC_STEPS=3`, `FRSPEC=True`) |
| `MAXREQ` / `CUDAGRAPH_MAXBS` | `2` / `2` | Clean B19 layout: exactly 2 online streams (Actor and Coach) |
| `MAMBA_CACHE` | `16` | 8 Mamba state slots per concurrent request |
| `CTX` / `CHUNK` / `MAX_PREFILL` | `65536` / `8192` / `16384` | Stateful Coach conversation budget (trimmed at `44000` tokens) |
| `MEMFRAC` / `KVDTYPE` / `SSM_DTYPE` | `0.94` / `fp8_e4m3` / `bfloat16` | VRAM memory and precision profile for `NvidiaRtxPro6000` |
| `USE_SOLVERS` / `FULL_COMMIT` | `True` / `False` | Hybrid dispatch (4 sample solvers plus Generalist); fast commit skips SGLang startup when `RERUN=False` |

### 3.2. Complete `QwenAgent` Feature-Flag Matrix

| Feature Flag | Origin | Default | Behavior and `OURS_STATS` Counter |
|---|---|---|---|
| `OURS_CTL_UNLABELLED` | **v7.0 (new)** | `True` | AST recovery of a single unlabelled `def control(s)` block (`ctl_unlabelled_rescued`) |
| `OURS_CTL_RESUME_T` | **v7.0 (new)** | `True` | Anchors quiet watchdog to true `resume_t` with renewal invariance |
| `OURS_INPUT_CONTRACT` | **v7.0 (new)** | `True` | Filters illegal whole-game inputs while retaining legal mixed components (`contract_filtered`) |
| `OURS_MELEE_PULSE` | **v7.0 (new)** | `True` | 100 ms / 200 ms / 0 ms melee attack pulse keeping directional movement (`melee_pulse_fires`) |
| `OURS_CALM_TURN_SETTLE` | **v7.0 (new)** | `True` | Early 2.55 s settle on calm boards (`quiet_tail >= 4`, `active < 0.008`), preserving 3.0 s on active boards (`calm_turn_early`) |
| `OURS_MOTION_WINDOW` | **v7.0 (new)** | `True` | Integrates directional keys over `[observed_from, el]` for `CtlTracker` / `s.me()` |
| `OURS_SAFE_CTL_SWAP` | v6.0 (retained) | `True` | Trials replacement controllers on live frame `ctl_vnow` before swapping (`ctl_swap_blocked`) |
| `OURS_TURN_RACE` | v6.0 (retained) | `True` | Blocks stale Coach clicks when Actor already clicked within radius 14 (`turn_race_blocked`) |
| `OURS_MENU_RECOVERY` | v6.0 (retained) | `True` | Scoped stale-menu note wipe, frozen A-B-A-B loop detection, and alternate key probe after 3 failed actions (`menu_alt_used`, `menu_notes_wiped`) |
| `OURS_CTL_PENDING_PRESS` | v6.1 (retained) | `True` | Protects active `sequence` actions with upcoming key/button presses within `<= 0.6 s` (`ctl_pending_press`) |
| `OURS_TURN_SCENE_GUARD` | v6.1 (retained) | `True` | Drops queued `turn_ops` on `delta > BIG_CHANGE = 0.22` (`turn_scene_dropped`) |
| `OURS_LOOKS` | B19 (base) | `True` | Appearance-based object tracking (`LOOK_SIDE=400`, `LOOK_KEEP=0.50`, `LOOK_OUT=0.15`) |
| `OURS_DIGIT_KEYS` | B19 (base) | `True` | Maps single digits after `tap`/`hold` to `Digit1`..`Digit9` instead of repeat counts |
| `OURS_FIELDS` / `OURS_REFLECT` | B19 (base) | `True` | Rescues markdown-formatted fields and records `REFLECT` logs (`fields_rescued`, `reflect`) |
| `OURS_CTL_RESUME` / `OURS_CTL_QUIET` | B19 (base) | `True` | Auto-resumes controller after brief flashes (`ctl_resume`) and extends quiet timeout to `15.0 s` |
| `OURS_START_CAP` / `OURS_STALL_FRAME` | B19 (base) | `True` | Caps startup steps and detects stalled frames |

### 3.3. Embedded 12-Unit Test Suite and End-to-End Verification

The notebook embeds `_run_v7_unit_tests()` (executed automatically on commit when `RERUN=False`) covering 12 unit tests across the B19 configuration and every feature flag, complemented by 7 end-to-end and red-green flag-toggle tests in [test_v7_offline.py](test_v7_offline.py):

1. **Test 1 (B19 `CFG` and `OURS_DIGIT_KEYS`)**: Verifies `MAXREQ == 2`, `MAMBA_CACHE == 16`, `CUDAGRAPH_MAXBS == 2`, and `tap 4 2` parsing to `Digit4`.
2. **Test 2 (`OURS_FIELDS` and `OURS_REFLECT`)**: Rescues markdown-styled `**screen**` and `**reflect**` fields into `notes` and `reflections`.
3. **Test 3 (`OURS_LOOKS`)**: Learns a `player` appearance template and re-localizes it via `st.see('player')` within 40 grid units.
4. **Test 4 (`OURS_CTL_UNLABELLED` and `OURS_SAFE_CTL_SWAP`)**: Recovers an unlabelled `def control(s)` block under `MODE: live`, rejects it under `MODE: turns`, and blocks a broken `1 / 0` replacement on `ctl_vnow`.
5. **Test 5 (`OURS_CTL_RESUME_T`)**: Verifies `resume_t = 30.0` on resume, confirms the quiet watchdog does not kill the controller at `32.0 s` despite `last_t = 5.0`, and verifies `resume_t` stays `30.0` on active renewal at `40.0 s`.
6. **Test 6 (`OURS_INPUT_CONTRACT`)**: Checks `keyboard`, `mouse`, and `space` detection, rejects `except` and conflicting-modality text, retains `d` in `hold d+Mouse 500 500`, converts mouse-only `hold` with `xy` to `move`, and strips illegal mouse `ACT` ops in `_turn_advice`.
7. **Test 7 (`OURS_MELEE_PULSE`)**: Verifies `melee_buttons` detects `('j', 'k')`, excludes `stamina` and `charge` games, and checks the `(100 ms, 200 ms, 0 ms)` sequence on both initial hold and `(keep)` frames.
8. **Test 8 (`OURS_MOTION_WINDOW`)**: Verifies `movement_window` over `[(200, 'a'), (200, 'd'), (100, '')]` returns `ArrowLeft`, `ArrowRight`, and `None` on each respective sub-interval, and confirms `Compiler` records `motion_steps`.
9. **Test 9 (`OURS_CALM_TURN_SETTLE`)**: Verifies `quiet_tail` resets to `0` at `active = 0.015 >= 0.008` and settles early at `12.60 s >= 10.0 + 2.55` after four calm observations.
10. **Test 10 (`OURS_TURN_RACE`)**: Exercises 12 boundary cases of `_turn_already_played` (near/far coordinates, crop `box`, local pixel change, `dblclick`/`rclick`, `live` mode) and state clearing in `reset_game()`.
11. **Test 11 (`OURS_MENU_RECOVERY`)**: Verifies frozen A-B-A-B loop detection, suppression when `active = 0.05`, and `'tap Enter'` fallback via `menu_alternative`.
12. **Test 12 (`OURS_CTL_PENDING_PRESS` and Dispatch)**: Confirms `_pending_press` preserves an active sequence with a `Space` press at frame `206` within `0.6 s`, allows preemption when only release steps remain, and routes sample games (`asteroid_capitalist`) versus hidden games (`None`).

[test_v7_offline.py](test_v7_offline.py) adds 7 direct `QwenAgent.step()` tests: verifying `LAB_ON` and `LabWorker` are absent, red-green flag toggles for `OURS_CALM_TURN_SETTLE` and `OURS_CTL_UNLABELLED`, end-to-end input-contract filtering, `MeleePulse` stepping, `movement_window` integration with a `ctl_track.update` spy, and `OURS_CTL_RESUME` recovery after a brief flash frame.

## 4. Verification Status, Hypothesis, and Limitations

### 4.1. Observed vs. Unknown Evidence

- **Observed**:
  - **Local offline suite**: Executing `python3 notebooks/v7-b19-plus/test_v7_offline.py` returned exit code `0`, passing all 12 embedded notebook unit tests and all 7 end-to-end / red-green tests (`ALL 12 v7.0 OFFLINE UNIT TESTS PASSED!` and `ALL v7.0 END-TO-END & RED-GREEN TESTS PASSED!`).
  - **Kaggle commit (`NvidiaRtxPro6000`)**: `nguyendanglong0708/gga-v7-0-hybrid-b19-generalist-agent` completed a fast commit in **127 s** with **12/12 unit tests PASS** directly on Kaggle infrastructure.
  - **Public LB score for `v7.0`**: **`0.355`** (`SubmissionStatus.COMPLETE`, `-0.055` relative to `v6.1` at `0.410`, `-0.034` relative to `v6` at `0.389`).
  - **Prior benchmark anchor**: `v6.1` (`v6-hybrid-looks-lab`, B20 + hardened `LabWorker`, `MAXREQ=4`) achieved **`0.410` Public LB** (`v6` achieved `0.389`).
- **Unknown**:
  - **Per-game attribution**: Because Kaggle returns only the aggregate 16-game Public LB score and B19 exhibits empirical run-to-run variance ($\mu = 0.380$, $\sigma \approx 0.020$, range `0.345` to `0.412` over 12 reads), a single `0.355` read cannot cleanly separate (i) a `-1.25 sigma` variance draw, (ii) genuine loss from removing our adaptive/protected `LabWorker` (which fixed raw B20's `5 s` thrashing and Coach overwrites), or (iii) a regression from one of the six bundled trajectory patches.
  - **Live SGLang startup latency under `RERUN=True`**: Because fast commit sets `FULL_COMMIT = False`, live SGLang initialization logs are not exposed from hidden-test scoring.

### 4.2. Expected Hypothesis and Trade-offs

- **Working hypothesis for `v7.0`**: Removing `LabWorker` contention lowers Fast Actor tail latency on real-time games, while the six trajectory patches address concrete score-loss mechanisms observed in prior runs (unlabelled controllers, post-resume quiet kills, contract-violating mixed commands, stuck melee holds, excess calm-board turn waits, and mislabelled `s.me()` motion windows). If this holds on the hidden evaluation set, `v7.0` is expected to improve over the `0.410` `v6.1` baseline.
- **Known limitations and trade-offs**:
  - **Regex conservatism**: Both `strict_control_contract` and `melee_buttons` rely on conservative regex patterns over `info['description']` and `info['controls']`. This minimizes false positives at the cost of false negatives when games phrase controls unusually.
  - **No automated `LabWorker` iteration**: On the small subset of games that benefit from multi-iteration controller tuning, removing `LabWorker` shifts all code repair onto the 6 s Background Coach loop (guided by `CONTROLLER` traces and `ctl_note`).
  - **Narrow `MeleePulse` scope**: `MeleePulse` currently applies only to actions with at most three standard base movement keys and the left mouse button; melee games using right-click attacks or non-standard action keys will not pulse.

### 4.3. Next Experimental Steps (`v7.1` and Qwen4 Transition)

1. **Controlled evaluation once `v7.0` Public LB lands**: If `v7.0` beats `0.410`, lock B19 (`MAXREQ=2`) as the default backbone for `v7.1`. If it regresses, inspect per-game interactions with `LabWorker` removal before deciding whether to retain the six patches on B19 or test a non-contending lightweight repair loop.
2. **Telemetry-driven `v7.1` pruning via `OURS_STATS`**: Record trigger counts for the new counters (`ctl_unlabelled_rescued`, `contract_filtered`, `melee_pulse_fires`, `calm_turn_early`) during smoke tests or local replays to drop low-value logic or widen conservative patterns where missed.
3. **Model backbone upgrade (Qwen4 branch)**: Keep agent-layer improvements (`QwenAgent` and the six `v7.0` patches) decoupled from the SGLang model config so Qwen4 can be evaluated on the exact same `Agent` interface and 12-unit offline suite without confounding architectural changes.
