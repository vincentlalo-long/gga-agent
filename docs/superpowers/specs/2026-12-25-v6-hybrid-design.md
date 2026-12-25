# GGA v6 Design Spec: Hybrid Generalist Agent (`B20+` — Solvers + B2 Fixes + Looks + Lab + Turn/Menu Guards)

**Date:** 2026-12-25
**Target Competition:** Kaggle `generalist-gaming-agent` (GGA, API v1.3)
**Target Score:** Public LB `>= 0.40` (with genuine lift on hidden games for Private LB)
**Notebook Output Directory:** `notebooks/v6-hybrid-looks-lab/`

---

## 1. Intent and the Why

### Empirical Context (`Observed`)
- **Evaluation structure**:
  - **Public LB (16 games)** = average of **4 sample games** (`4/16 = 0.250` ceiling) + **12 hidden games** (`12/16 = 0.750` ceiling).
  - **Private LB (16 games)** = average of **16 completely different hidden games** (`0` sample games).
- **Previous project baseline**:
  - `v5` (`notebooks/v5-pure-ozertuu/`, ref `60220607`, Pure Generalist without sample solvers): **`0.189` Public LB**.
  - `ozertuu/gga-agent-0-429` (same Qwen3.8 stack + 4 sample solvers): **`0.429` Public LB**.
- **Variance reality check (`goodpjw2008`, 68 submissions across 19 minor variants of `ozertuu v21`)**:
  - Mean Public LB = **`0.362`**, std = **`0.019`** (`p = 0.64`, no statistically significant difference across prompt/timing/memory tweaks).
  - 80% of runs land in `0.341–0.384`; `0.429` was a high-variance tail draw (~+3.5σ).
  - Simply re-attaching the 4 sample solvers to `v5` yields an expected score around `~0.365`, **not** a reliable `>= 0.40`.

### 1.1 Upstream Provenance & Porting Strategy (Designer's Call)
`v6` is a **curated port-and-integrate build** (NOT a clean-room re-implementation of CV tracking or replay sandboxing), preserving verified Apache-2.0 upstream implementations and focusing engineering effort on safe integration, bug closure, concurrency contracts, and testing:

| Subsystem | Upstream Source (to pin in gitignored `data/ref/`) | Integration Mode |
|---|---|---|
| Base Qwen3.8 SGLang stack, B2's 7 fixes, `Looks` (B19), `LabWorker` + `lab_worker.py` (B18/B20) | `goodpjw2008/gga-many-versions-no-clear-gain-lb-0-414` (B20, Apache 2.0; built on `ozertuu` v21 + `kindasomethin` + `dfranzen` + `nihilisticneuralnet`) | Port core algorithms, prompts, `Looks` CV math, and `lab_worker.py` verbatim; add explicit throttling & Coach/Lab conflict guards defined in Section 5.4.C |
| 4 Sample-Game Pixel Solvers & `Dispatch` | `data/ref/ozertuu/gga-agent-0-429.ipynb` (`huikang` solvers, already in repo) | Port verbatim under `USE_SOLVERS = True` |
| `Turn-Race` toggle-undo guard (`_turn_already_played`) | `kalidenaiarys/gga-visual-cycle-memory-qwen3-8-flash-next` | Port `_turn_already_played` + `_turn_advice` hook + `next_entry['source']` wiring |
| Scoped menu cleanup & frozen `A-B-A-B` loop recovery | `data/ref/dennis6886/gga-agent-qwen-actor-and-background-coach.ipynb` (already in repo) | Port `menu_alternative`, frozen-screen `A-B-A-B` check, and menu-exit note wipe |
| Safe controller replacement trial (`OURS_SAFE_CTL_SWAP`) | `flexonafft/qwen-you-have-10-minutes-gga` | Port trial-before-replace guard in `_ctl_advice` |

All upstream authors and notebooks will be explicitly credited in the `v6` notebook header.

### Why This Design
To push **expected** Public LB into `>= 0.40` (and improve Private LB rather than only farming sample games), `v6` combines:
1. **Verified Public LB Floor (`~0.24–0.25`)**: Re-enable the 4 pixel solvers for the 4 sample games (user approved Hybrid mode).
2. **Real Structural Fixes for Hidden Games**: Address the 4 root failure modes observed in the Qwen3.8 Actor–Coach–Controller architecture:
   - **Blind 5 Hz controllers** (`s.me` fails nearly 100% on real jam games; single-color `s.find` hits background) → fixed via **`Looks`** appearance-based object tracking (93% vs 35% exact-box accuracy offline).
   - **Unverified controllers burning game time** (Coach writes Python `control(s)` blind from one frame) → fixed via **`LabWorker`** (3rd async SGLang stream with a sandboxed Python replay tool on a 30s frame recording, triggered only on stagnation).
   - **Turn-based toggle-undo races & parser/lifecycle bugs** → fixed via **B2's 7 verified bugfixes**, **`Turn-Race` guard** (delayed Coach click after Actor click), and **conservative frozen-menu / A-B-A-B loop recovery**.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **G1**: Produce a clean, self-contained Kaggle submission notebook `notebooks/v6-hybrid-looks-lab/gga-v6-hybrid-looks-lab.ipynb` + `kernel-metadata.json` targeting Public LB `>= 0.40` and higher hidden-game average on Private LB.
- **G2**: Keep 100% of hidden games routed exclusively through the upgraded Generalist AI (`StartStepAgent(V6Agent)`), with zero game-specific heuristics for hidden games.
- **G3**: Gate every major subsystem behind explicit boolean feature flags so any regression can be bisected cleanly in one line.
- **G4**: Pass an automated offline unit-test suite (covering parser, `Looks`, `LabWorker` replay sandbox, `Turn-Race`, menu/loop recovery, and `Dispatch`) and a full GPU smoke test on Kaggle RTX Pro 6000 before submitting.

### Non-Goals
- **NG1**: Achieving `>= 0.40` as Pure Generalist (0 sample solvers) in `v6` — explicitly deferred per user decision ("chấp nhận hybrid").
- **NG2**: Changing the base VLM away from `Qwen3.8-Flash-Next (W4A16 AutoRound + Albucino MTP drafter)`.
- **NG3**: Adding per-genre heuristic controllers (`Wayfinder`, `OrbitAgent`, `Surveyor`, `CycleMemory`, `ForecastAgent`) — excluded because public multi-run benchmarks showed no gain or regressions (`B14` mean `0.354 < B2 0.366`; `kalidenaiarys V14` `0.366`).

### Anti-Goals (Failure Modes to Actively Prevent)
- **AG1 — Startup timeout (> 15 min)**: Adding `LabWorker` or extra installs must NOT push SGLang startup past `SERVE_AT_S = 13.5 min`.
- **AG2 — Actor latency regression during active gameplay**: `LabWorker` must NEVER run during healthy scoring play or turn-mode holds, and must never stall the Fast Actor beyond its normal ~0.25–0.5s cadence.
- **AG3 — Destroying a working controller**: A replacement controller from Coach or Lab must be trial-tested before replacing an active working controller; a failed trial must preserve the existing controller.
- **AG4 — Broad note wiping**: Never clear Coach `notes` broadly during gameplay (caused `dennis6886` V74 to drop `0.388 → 0.353`). Only wipe confirmed stale menu notes when exiting a menu scene.
- **AG5 — Silent dead-code hooks**: Every cross-module field dependency (e.g., `next_entry['source']` for `Turn-Race`, `looks.snapshot()` for `LabWorker`) must be explicitly wired and unit-tested.

---

## 3. Hard Constraints & Runtime Environment

| Constraint | Value / Source (`Observed`) |
|---|---|
| Hardware | Kaggle `NvidiaRtxPro6000` (96 GB VRAM, Blackwell SM120) |
| Network | Strictly offline (`enable_internet: false`) |
| Docker Image | `gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435` (verified in `v5`) |
| Competition Limits | Startup `<= 15m` (`SERVE_AT_S = 13.5m`), `step() <= 90s`, total rerun `<= 9h`, `10 min/game` |
| Protocol | `gga.protocol` API v1.3 (`MAX_KEYS=8`, `MAX_STEPS=200`, `MAX_HOLD_MS=10000`, 20 FPS, grid every 4 frames = 200ms) |
| Kaggle Inputs | Competition: `generalist-gaming-agent`<br>Dataset: `dfranzen/pennyroyal-v253`<br>Models: `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1`, `dfranzen/albucino-qwen3-8-flash-next-drafter/Transformers/default/1`<br>Kernel cache: `ozertuu/gga-0-397-sglang-cache-builder` (verified in `v5`; builder may verify `0-414` only if identical `sgl-intel-prebuilt.tar*` format is confirmed) |

---

## 4. Architectural Decisions (Ownership Matrix)

- **User-decided**:
  - Accept **Hybrid** mode (include the 4 sample-game solvers alongside the Generalist AI).
  - Target `>= 0.40` Public LB on `v6`.
  - Delegated specific AI architecture selection to the designer ("cứ làm cái nào theo bạn là tốt nhất đi").

- **Designer's calls (marked explicitly for user review)**:
  1. **Full `B20+` architecture with `LabWorker` enabled by default (`LAB_ON = True`)**: Because `LabWorker` is strictly gated to fire only after `25s` of score stagnation (`LAB_STALL_S = 25.0`), it adds near-zero overhead on games that are already scoring while giving the biggest upside on stuck real-time hidden games (the exact failure mode holding B2 at `0.366` mean).
  2. **Restore proven B2 timing defaults instead of `v5`'s untuned changes**: Use `PLAN_EVERY_S = 15.0`, `PLAN_MIN_GAP_S = 6.0`, `ACT_SECONDS = 0.25`, `ACT_MAX_TOKENS = 56`, `COMMIT_MAX_S = 1.5`, `COACH_THINK = 2000`. (`v5`'s `12s / 64 / 1.8s` had no empirical lift and increased Coach load.)
  3. **Selective integration of `Turn-Race` (`kalidenaiarys`) + scoped menu/A-B-A-B cleanup (`dennis6886`) + safe controller swap (`flexonafft`)**: Include only surgical, unit-testable bugfixes with clear failure mechanisms; reject heuristic gameplay overrides (`CycleMemory`, `Wayfinder`, `OrbitAgent`, `Surveyor`, `ForecastAgent`).
  4. **Mandatory full GPU commit smoke test (`FULL_COMMIT = True`) on the first push of `v6`**: Because `v6` changes SGLang `MAXREQ` from `2 → 4` and introduces `lab_worker.py` subprocess execution, we must observe real startup time, VRAM stability, and Actor latency on RTX Pro 6000 before submitting. (After a clean smoke test, `FULL_COMMIT` can stay `True` if commit completes within Kaggle session limits, or be flipped only if commit-time quota is tight — never submit an unverified SGLang config change.)

---

## 5. System Architecture & Component Specification

### 5.1 High-Level Control Flow

```
Observation (20 FPS / 4-frame grid = 200ms)
   │
   ▼
[Dispatch] (solvers/dispatch.py)  ◄── gated by USE_SOLVERS = True
   ├── Matches 1 of 4 sample games (by game_id or exact description prefix)
   │      └──► Pixel Solver (asteroid_capitalist / blarglike / cavebots / off_line)
   │
   └── Any other game (12 hidden Public / 16 hidden Private)
          └──► [StartStepAgent] (o1_agent.py + OURS_START_CAP)
                  ├── Opening/confirmed menu within cap & no active controller/turn_hold
                  │      └──► Deterministic start-screen probe
                  └── Gameplay
                         └──► [V6Agent(QwenAgent)]
                                ├── 5 Hz Python Controller (with `Looks` s.see / s.all + safe swap + hit-flash resume)
                                ├── Turn-Mode Handoff (with `Turn-Race` toggle-undo guard)
                                ├── Fast 1-Image Actor (SGLang slot 1, 0.25s budget, +stall-frame on freeze)
                                ├── Async Stateful Thinking Coach (SGLang slot 2, 64k convo, OBJECTS + REFLECT + CODE)
                                └── Async LabWorker (SGLang slot 3 + isolated `lab_worker.py` subprocess, 30s recording, fires only on >=25s score stall)
```

### 5.2 SGLang Serving Configuration (`CFG`)
Upgraded from `v5` (`MAXREQ=2`) to support concurrent Actor + Coach + Lab without queueing starvation:
- `CTX = 65536` (64k context for stateful Coach)
- `MEMFRAC = 0.94`
- `MAXREQ = 4` (Actor + Coach + Lab + 1 spare)
- `CUDAGRAPH_MAXBS = 4`
- `MAMBA_CACHE = 32` (8 Mamba slots × 4 requests; exact ratio proven in `goodpjw2008` B18/B20)
- `CHUNK = 8192`, `MAX_PREFILL = 16384`
- `KVDTYPE = "fp8_e4m3"`, `SSM_DTYPE = "bfloat16"`, `MAMBA_RADIX = "extra_buffer"`, `GDN_MTP_CACHE_MODE = "none"`
- `SPEC = True` (Albucino MTP drafter, `SPEC_STEPS = 3`, `FRSPEC = True`)
- `SERVE_AT_S = 13.5 * 60` (hard wait cap inside 15m startup limit)
- Weight precache: `threads = 8` in background while extracting prebuilt SGLang + SM120 cache (`sgl-intel-prebuilt.tar*`) and installing Chromium.

### 5.3 Feature Flag Registry (Top of Agent Cell)
All `v6` additions MUST be controlled by top-level flags and tracked in `V6_STATS` (printed periodically and at episode end):
```python
USE_SOLVERS = True          # Route 4 sample games to pixel solvers via Dispatch
OURS_FIELDS = True          # Case-insensitive / bold-tolerant Coach field rescue
OURS_DIGIT_KEYS = True      # Fix `tap 4 2` -> press key '4' twice (not dropped)
OURS_CTL_RESUME = True      # Resume controller after brief >22% hit-flash/shake
OURS_CTL_QUIET = True       # Extend controller '' keep-input timeout 5s -> 15s
OURS_REFLECT = True         # Post-game-over REFLECT: cause; change memory (last 3)
OURS_START_CAP = True       # Cap start-step menu lock on static-looking playfields
OURS_STALL_FRAME = True     # Add 384px diff frame to Actor when frozen/looping
OURS_LOOKS = True           # Appearance-based object tracking (OBJECTS -> s.see/s.all)
LAB_ON = True               # 3rd async stream + Python replay sandbox on >=25s stall
LAB_LOOKS = True            # Allow Lab to audit/correct Looks boxes on recorded paths
OURS_SAFE_CTL_SWAP = True   # Trial replacement controller before dropping active one
OURS_TURN_RACE = True       # Suppress stale Coach re-click after Actor toggle click
OURS_MENU_RECOVERY = True   # Stale menu note wipe + frozen A-B-A-B loop + 3-fail menu alt
```

### 5.4 Component Details & Critical Wiring Contracts

#### A. Layer 1 — B2 Core Bugfixes (from `goodpjw2008` B2)
1. **`OURS_FIELDS`**: Regex `_FIELD = re.compile(r'^\s*\**\s*(SCREEN|SCORE|LEARNED|REFLECT|PLAN|MODE|ACT|OBJECTS|CODE)\s*\**\s*:', re.I)` plus fallback rescue if a field had Markdown formatting.
2. **`OURS_DIGIT_KEYS`**: In `parse_program`, a lone digit immediately following `tap`/`press`/`key`/`hold`/`keys` (e.g., `tap 4 2` or `tap 1`) is parsed as the key `'4'` (with repeat count `2`), never consumed as a repeat count for a missing key.
3. **`OURS_CTL_RESUME`**: When `delta > BIG_CHANGE` stops an active controller, snapshot `_pre_small`; if a subsequent frame within a short window matches `_pre_small` again (meaning it was a transient flash/explosion/shake, not a true scene/menu change), resume the paused controller instead of discarding it.
4. **`OURS_CTL_QUIET`**: When a controller returns `''` (keep current hold), allow `15.0s` (instead of `5.0s`) before stopping it as silent.
5. **`OURS_REFLECT`**: Extend Coach prompt to fill `REFLECT: cause; change` when a run ends / game over occurs; retain the last 3 non-empty reflections across retries within the same 10-minute episode.
6. **`OURS_START_CAP`**: Enforce a strict wall/game-time cap in `StartStepAgent` so opening-screen probes cannot permanently block the model agent when gameplay looks visually close to frame 0.
7. **`OURS_STALL_FRAME`**: When `self.frozen >= 2` or `self._looping()`, include an auxiliary 384px previous/diff frame in the Actor request so the Actor can visually see why its input failed.

#### B. Layer 2 — `Looks` Appearance Tracker (from `goodpjw2008` B19/B20)
- **Coach output schema**: Optional `OBJECTS: name x1 y1 x2 y2; ...` (0–999 crop-relative tight bounding boxes on the NOW frame).
- **Model learning**: `look_view(frame, fbox)` + `Looks` extracts discriminative RGB histogram (foreground vs rest-of-frame) + compact pattern templates (including horizontal/vertical mirror and 90° rotations).
- **Controller API**: `CtlState` exposes:
  - `s.see(name)` → best matching `Blob` or `None` (~4ms/call)
  - `s.all(name)` → list of matching `Blob`s
  - Calling with an unnamed object raises a clear `KeyError` mentioning the `OBJECTS` line so Coach/Lab sees the exact fix.
- **Self-correction**: Capture `self.look_req = self.looks.snapshot()` when a Coach request is sent; when Coach replies with `OBJECTS:`, match against `look_req` frame; if Coach's new box disagrees with the tracked location, re-learn the appearance model from the new box.

#### C. Layer 3 — `LabWorker` Replay-Verified Controller Synthesis (from `goodpjw2008` B18/B20 + `flexonafft` safe swap + v6 concurrency guards)
- **Process isolation**: Separate script `/kaggle/working/lab_worker.py` (ported from `goodpjw2008` B20) spawned lazily on first Lab call via `subprocess.Popen` (`stderr=DEVNULL`). Each `call(op, arg, timeout=10.0)` uses `select` deadline enforcement; on timeout/crash, the worker process is killed and restarted cleanly without affecting `step()`. Call `LAB.worker.stop()` in `_new_game` so no state leaks across episodes.
- **SGLang client & conversation model**:
  - `Lab` calls SGLang (`FLASH_URL`) directly (decoupled from `FlashNextBackend._converse` and its `SCREEN`-only fallback).
  - Persistent per-game `self.lab_convo = {'messages': [], 'tokens': 0}`, reset in `_new_game` and trimmed whenever `tokens > LAB_TRIM_AT = 26000`.
  - Round-opening turn is **multimodal** with **2 images** (`self._plan_images(el)[-2:]`: ~3s ago and NOW) + text summary (brief, Coach notes, tracker summary, controller score ledger, `OBJECTS` list, recent `ctl_events`, last 6 inputs). Turns 2–5 inside a round are **text-only** (stdout from `lab_worker.py`).
  - Within each turn: `LAB_THINK = 800`, `LAB_OUT = 1600`, `temperature = 0.6`; if output is cut off or empty, fallback retry with `enable_thinking = False`, `temperature = 0.0`, `max_tokens = LAB_OUT`.
- **Recording buffers**:
  - `self.lab_rec = deque(maxlen=150)` (~30s at 5 Hz of `(t, small_uint8_view, running_cmd)`), cleared on crop change or >3s frame gap.
  - `self.lab_views = deque(maxlen=LAB_VIEWS)` (higher-res frames for `Looks` auditing, cleared automatically if crop shape changes).
- **Score parsing (`self.lab_rise`) & throttling (Designer's Call — closes B20 slot-3 saturation risk on `SCORE: ?` games)**:
  - Parse Coach's latest `SCORE:` string via `_lab_num(text)`: first regex match `r'-?\d+(?:[.,]\d+)*'` (commas stripped → `float`; `None` if no digits).
  - `self.lab_rise` starts at `0.0` in `_new_game` and updates to `el` whenever a new Coach `SCORE:` reading is strictly greater than the previous numeric reading (`val > self.lab_read[1]`).
  - On `SCORE: ?` / non-numeric games, `self.lab_rise` stays `0.0`, so Lab is still allowed to trigger once `el >= 25.0s` (not permanently disabled).
  - **Trigger gating (`_lab_due`)**: Must satisfy ALL of: `LAB_ON`, `not self.turn_hold`, `bool(self.notes)`, `not coach_reads_menu(self.notes)`, `'turn' not in latest_mode.lower()`, `len(self.lab_rec) >= 25`, `el - self.lab_rise >= LAB_STALL_S` (`25.0s`), `el >= self.lab_next_ok` (adaptive cooldown), and no Lab future/hold active.
  - **Adaptive retry cooldown** (replaces raw B20's flat `LAB_GAP_S = 5.0` to prevent back-to-back Lab thrashing on `SCORE: ?` or persistently stalled games):
    - After Lab **installs** a controller: `self.lab_next_ok = el + LAB_INSTALL_GAP_S` (`15.0s`, giving the new controller 15s to play & score before Lab starts another round).
    - After Lab returns **empty / stale / refused**: `self.lab_next_ok = el + LAB_EMPTY_GAP_S` (`20.0s`, stepping up to `30.0s` after 2 consecutive empty rounds; reset back to normal on any score rise or scene change).
  - Only **1 Lab round** in flight at a time, on a dedicated `ThreadPoolExecutor(max_workers=1)`.
- **Lab multi-turn loop**: Up to `LAB_STEPS = 5` turns per round:
  - ```` ```analyze ```` blocks: inspect frames, colors, moving blobs, and `Looks` tracked paths (`_a_track`) against held keys; can emit corrected `OBJECTS:` boxes.
  - ```` ```controller ```` blocks: compiled and replayed on the last 15s of `lab_rec`; reports runtime errors, call speed, query hit rates, and emitted commands.
  - `SUBMIT` (or end-of-round handoff of last passing tested controller).
- **Coach ↔ Lab Ownership & Conflict Resolution Contract (Designer's Call — prevents Coach/Lab thrashing)**:
  - **Lab respects fresh Coach controllers**: If Coach installed a newer controller while Lab was running (`c.src != src0`), Lab places its candidate in `self.lab_hold` and waits `LAB_SETTLE_S = 12.0s`; if the active controller scores during that window (`el - self.lab_rise < 12.0s`), Lab discards its candidate (`lab_scoring`).
  - **Coach respects fresh Lab controllers (`LAB_PROTECT_S = 12.0`)**: Track `self.lab_installed_t` and `self.lab_looks_t` (reset to `-1e9` in `_new_game`). When a Coach reply arrives (`_read_advice`), pass its dispatch timestamp `t_req`:
    - If `t_req < self.lab_installed_t` (Coach started thinking *before* Lab installed its verified controller) OR `el - self.lab_installed_t < LAB_PROTECT_S` while `self.ctl` is active and owned by `'lab'`, **do NOT let Coach execute `CODE: none` or overwrite `self.ctl`** (Coach still updates `PLAN`/`LEARNED`/`SCORE` normally).
    - If `t_req < self.lab_looks_t`, **do NOT let that stale Coach reply overwrite `OBJECTS:` entries that Lab just audited/corrected**.
  - **Cross-notification**: `_lab_install` appends `lab installed {el:.1f}s` and `lab object {el:.1f}s {n} at {box}: {res}` into `self.ctl_events` (included in Coach's next prompt), so subsequent Coach turns see Lab's handoff and audited objects.
  - **Safe Swap (`OURS_SAFE_CTL_SWAP`)**: Inside `_ctl_advice`, compile and `ctl_trial` any replacement controller (from Coach or Lab) on recent frames BEFORE mutating `self.ctl`. If compilation or trial fails while an active `self.ctl` is running (`self.ctl.on`), preserve the existing controller and append the error to `self.ctl_events`.
  - **Staleness guards**: Discard Lab result if `epoch != self.game_epoch`, `el - t_req > LAB_STALE_S` (`70.0s`), `self.turn_hold`, or `lab_hold` ages past `30.0s`.

#### D. Layer 4 — `Turn-Race` Guard & Conservative Menu/Loop Recovery
1. **`Turn-Race` Guard (`OURS_TURN_RACE`, from `kalidenaiarys`)**:
   - **Mandatory wiring**:
     - Capture `self.plan_view, self.plan_box, self.plan_size = small.copy(), self.box, (W, H)` at the exact moment a Coach request is dispatched (and reset all three to `None` in `_new_game` / `reset_game`).
     - Record `'source': self.mode` on `self.next_entry` inside `_send(...)` so `_turn_already_played` can distinguish Actor clicks (`source == 'act'`) from Coach/unstick clicks.
   - **Trigger condition** inside `_turn_advice`: when `MODE: turns` proposes a single `click(x, y, button)` and the most recent completed action after `self.plan_t` was an Actor single `click` with the same button within radius `14` (0–999 grid units), AND the `5×5` thumbnail patch around `(cx, cy)` shows concentrated local change (`(patch > 0.12).sum() >= 4` and `patch.mean() > 0.06 + 3 * diff.mean()`), set `self.turn_ops = None` and `self.turn_until = self.last_elapsed` (settle and re-plan from fresh board instead of toggling the tile back off).
   - Preserves multi-step sequences, `dblclick`, right-clicks vs left-clicks, and keyboard commands untouched.
2. **Conservative Menu & Loop Recovery (`OURS_MENU_RECOVERY`, from `dennis6886`)**:
   - **Scoped stale-menu note cleanup**: Clear `self.notes = ''` ONLY when a big scene change transitions out of a confirmed menu (`coach_reads_menu(self.notes)`), and do not accept a delayed Coach menu-only note when `allow_actions` is False after scene change.
   - **Confirmed frozen `A-B-A-B` loop detection**: In `_looping()`, in addition to the existing 4-identical-action check, flag a 4-action alternating pattern `a == c and b == d and a != b` ONLY when `self.frozen >= 3`, all 4 entries share the same non-empty `key`, `len(changes) >= 3`, `max(changes) < FROZEN_EPS`, and `max(active) < FROZEN_EPS`.
   - **3-failure menu alternative**: When `self.frozen >= 3`, `self.mode in ('act', 'unstick')`, and `coach_reads_menu(self.notes)`, if the same proposed command failed 3+ consecutive times on the same unmoving menu screen, try an unseen fallback from `('tap Enter', 'tap Space', 'tap ArrowDown; tap Enter')`.

#### E. Sample-Game Solvers & Dispatch (`USE_SOLVERS = True`)
- Reuse the exact verified `solvers/` modules from `data/ref/ozertuu/gga-agent-0-429.ipynb`:
  - `solvers/__init__.py`, `solvers/dispatch.py`, `solvers/asteroid_capitalist.py`, `solvers/blarglike.py`, `solvers/cavebots.py`, `solvers/off_line.py`, `solvers/generic.py`.
- Top-level `Agent(Dispatch)` wraps `fallback=StartStepAgent()` where `MODEL_AGENT = V6Agent`.
- **Reset contract**: On new game (`elapsed_s < last_elapsed` or `(elapsed_s == last_elapsed and not last_action)`) or `reload`/`relaunch`, reset both solver/fallback and `V6Agent` (including `lab_fut`, `lab_rec`, `lab_views`, `looks`, `plan_view`, `reflections` on new game). Keep `LabWorker` subprocess stopped or idle on sample games (it only spawns lazily when `V6Agent` enters `_lab_due`).

---

## 6. Verification & Submission Plan

### 6.1 Automated Offline Unit Tests (Notebook Cell, runs when `not RERUN`)
Must pass with 0 failures before pushing:
1. `test_digit_keys()`: verifies `parse_program('tap 4 2')`, `parse_program('tap 1')`, `parse_program('hold w 500')`.
2. `test_fields_and_reflect()`: verifies bold/lowercase `**mode**: turns`, `**reflect**: hit wall; steer earlier`, `**objects**: player 100 100 160 160`.
3. `test_looks_tracker()`: synthetic moving colored sprite on textured background; verifies `Looks` learns box, tracks shifted/mirrored sprite via `s.see('player')` within 10px, and updates on re-box.
4. `test_lab_worker_sandbox()`: spawns `lab_worker.py`, loads synthetic recording, runs `analyze` and `replay` on a valid controller (passes) and an infinite-loop/slow controller (caught by timeout & cleanly restarted).
5. `test_safe_ctl_swap_and_lab_ownership()`: verifies (a) a broken replacement controller leaves the active controller intact and logs the error, (b) a stale Coach reply (`t_req < lab_installed_t`) cannot `CODE: none` or overwrite a Lab-installed controller or Lab-audited `Looks` box, and (c) Lab adaptive cooldown blocks back-to-back re-triggering on `SCORE: ?` games (`lab_next_ok` enforced).
6. `test_turn_race()`: covers cropped coordinates, Actor click vs non-Actor click, pending input, different target, HUD-only change, `dblclick`, button mismatch, live mode, and `reset_game`.
7. `test_menu_and_abab_loop()`: verifies `A-B-A-B` triggers on confirmed frozen screen and does NOT trigger when screen is moving (`active >= FROZEN_EPS`), plus 3-failure menu alternative.
8. `test_dispatch_routing()`: verifies the 4 sample descriptions route to their solvers and an unknown description routes to `StartStepAgent(V6Agent)`.

### 6.2 Kaggle GPU Verification (`FULL_COMMIT = True` on Commit v1)
- Push `notebooks/v6-hybrid-looks-lab/` to Kaggle (`NvidiaRtxPro6000`).
- Verify in commit logs before calling `kaggle competitions submit`:
  - All 8 offline unit tests pass.
  - SGLang boots with `MAXREQ=4`, `MAMBA_CACHE=32`, `SPEC=True` well under `13.5m` (target `~6–8m` with prebuilt SM120 cache).
  - No CUDA OOM, no KV-cache assertion errors, `GGAInferenceServer` starts cleanly.
  - Local smoke episode runs cleanly with `refused=0` (and test both a sample game via `Dispatch` and a `V6Agent` blind-mode turn if practical in the smoke cell).
- **Decision rule on submission**: Submit only after commit status is `COMPLETE` and logs confirm zero startup/runtime errors.
- **Expectation calibration (variance honesty)**: Because Public LB variance is `~±0.019`, one single run around `0.38–0.39` does not automatically invalidate the architecture, and one run at `0.42` should be evaluated alongside `V6_STATS` (if visible in local smoke runs) and Private LB fundamentals.

---

## 7. Risks, Trade-Offs & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| `MAXREQ=4` + `MAMBA_CACHE=32` changes VRAM headroom or startup cache hit | Low–Med | High (OOM or >15m timeout) | Exact config already ran 7+ times in `goodpjw2008` B18/B20 on RTX Pro 6000; verify via `FULL_COMMIT=True` before submitting. Fallback: flip `LAB_ON=False`, `MAXREQ=2`, `MAMBA_CACHE=16`. |
| `LabWorker` concurrent prefill slows Fast Actor during stagnant real-time games | Med | Med | Gated strictly by `LAB_STALL_S=25.0`, `LAB_GAP_S=5.0`, `LAB_THINK=800`, and `not turn_hold`; only runs when current strategy is already failing to score. |
| `Looks` + `REFLECT` + `OBJECTS` prompt additions degrade Coach format compliance | Med | Med | `OURS_FIELDS` case/bold-insensitive parser rescues minor format drift; `Looks` is optional (existing `s.find`/`s.moving`/`s.me` remain intact). |
| `Turn-Race` false positive on animated puzzle/card games | Low–Med | Low–Med | Requires ALL 4 conditions: `MODE: turns`, single Actor click within 14/1000 radius, same button, AND concentrated local change (`patch.mean > 0.06 + 3*diff.mean`). |
| `lab_worker.py` subprocess leaks memory or hangs across 32 games | Low | High | Hard 10s `select` timeout kills & restarts worker; explicitly call `LAB.worker.stop()` on `_new_game` (or cap recording size strictly at `LAB_REC=150`). |

---

## 8. Left to the Builder

- Exact notebook cell layout and ordering (follow the established modular cell structure: Config → SGLang Launch → Backends → `V6Agent` + `Looks` + `Turn-Race` + `Menu Recovery` → `LabWorker` → `o1_*` StartStep → `solvers/` → `Dispatch` → Offline Unit Tests → Serve/Submit).
- Helper function naming and internal structuring as long as all feature flags in Section 5.3, all wiring contracts in Section 5.4, and all 8 unit tests in Section 6.1 are implemented and verified.
- Choosing the exact Kaggle kernel slug (e.g., `nguyendanglong0708/gga-v6-hybrid-looks-lab`) and updating `README.md` after verification/submission.
