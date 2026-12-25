# GGA v6 Hybrid B20+ Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, locally unit-test, and GPU-verify a Kaggle submission notebook `notebooks/v6-hybrid-looks-lab/gga-v6-hybrid-looks-lab.ipynb` combining 4 verified sample-game solvers with an upgraded Qwen3.8-Flash-Next Generalist AI (`B2` 7 fixes + `Looks` + `LabWorker` with adaptive throttling & Coach/Lab conflict protection + `Turn-Race` guard + conservative menu/A-B-A-B loop recovery + safe controller swap).

**Architecture:** Reproducible Python builder script (`notebooks/v6-hybrid-looks-lab/build_v6_notebook.py`) assembles the self-contained Kaggle notebook from pinned Apache-2.0 upstream kernels in gitignored `data/ref/`, injects surgical, flag-gated `v6` patches and an embedded offline unit-test suite, and validates everything locally before pushing to Kaggle RTX Pro 6000 (`FULL_COMMIT = True`).

**Tech Stack:** Python 3.12+, Jupyter `.ipynb` (nbformat 4), SGLang (Pennyroyal v2.5.3, W4A16 AutoRound + Albucino MTP drafter, `MAXREQ=4`, `MAMBA_CACHE=32`), NumPy, Pillow, `gga.protocol` v1.3, Kaggle CLI.

**Spec:** [docs/superpowers/specs/2026-12-25-v6-hybrid-design.md](../../specs/2026-12-25-v6-hybrid-design.md)

## Global Constraints

- Hardware: `NvidiaRtxPro6000` (96 GB VRAM, SM120), offline (`enable_internet: false`).
- Verified Docker Image: `gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435`.
- Competition budgets: Startup `<= 15m` (`SERVE_AT_S = 13.5 * 60`), `step() <= 90s`, total rerun `<= 9h`, `10 min/game`.
- SGLang config: `CTX=65536`, `MEMFRAC=0.94`, `MAXREQ=4`, `CUDAGRAPH_MAXBS=4`, `MAMBA_CACHE=32`, `CHUNK=8192`, `MAX_PREFILL=16384`, `SPEC=True`, `FRSPEC=True`.
- B2 timing defaults preserved: `PLAN_EVERY_S=15.0`, `PLAN_MIN_GAP_S=6.0`, `ACT_SECONDS=0.25`, `ACT_MAX_TOKENS=56`, `COMMIT_MAX_S=1.5`, `COACH_THINK=2000`.
- All `v6` features must be gated by top-level flags (`USE_SOLVERS`, `OURS_FIELDS`, `OURS_DIGIT_KEYS`, `OURS_CTL_RESUME`, `OURS_CTL_QUIET`, `OURS_REFLECT`, `OURS_START_CAP`, `OURS_STALL_FRAME`, `OURS_LOOKS`, `LAB_ON`, `LAB_LOOKS`, `OURS_SAFE_CTL_SWAP`, `OURS_TURN_RACE`, `OURS_MENU_RECOVERY`).
- Do NOT modify or commit local-only `docs/report.html` or gitignored `data/`.

## Review Focus

Five edge cases/failure modes implied by the spec that could silently break runtime behavior if untested:
1. **`SCORE: ?` / non-numeric game infinite Lab loop**: When Coach never parses a numeric score, `lab_rise` stays `0.0`; `_lab_due` MUST enforce `lab_next_ok` adaptive cooldown (`15s` post-install, `20s` → `30s` post-empty/refused) and reset streak on score rise or scene change. (Pinned in Task 3)
2. **Stale Coach reply arriving after Lab installs a controller or audits `Looks`**: A Coach turn with `t_req < lab_installed_t` or inside `LAB_PROTECT_S = 12.0s` MUST NOT emit `CODE: none` or overwrite Lab's controller, and `t_req < lab_looks_t` MUST NOT overwrite Lab-audited `OBJECTS:`. (Pinned in Task 3)
3. **Cross-game state leak across 32 consecutive games**: Calling `reset_game()` / `_new_game()` MUST clear `plan_view`, `plan_box`, `plan_size`, `lab_installed_t`, `lab_looks_t`, `lab_next_ok`, `lab_empty_streak`, `ctl_owner`, `looks`, and stop `LAB.worker` subprocess cleanly. (Pinned in Task 3)
4. **`Turn-Race` silent dead-code wiring**: `_send()` MUST tag `next_entry['source'] = self.mode` and `_step()` MUST snapshot `(plan_view, plan_box, plan_size)` on Coach dispatch; otherwise `_turn_already_played` silently returns `False` forever. (Pinned in Task 3)
5. **`lab_worker.py` subprocess hang or syntax/runtime crash**: An infinite-loop or slow controller inside `lab_worker.py` MUST be killed within timeout and transparently restarted so a subsequent valid replay still succeeds. (Pinned in Task 3)

---

### Task 1: Pin Upstream Reference Notebooks into `data/ref/`

**Files:**
- Populate (gitignored): `data/ref/goodpjw2008/`, `data/ref/kalidenaiarys/`, `data/ref/flexonafft/`

**Interfaces:**
- Produces: Local pinned copies of `goodpjw2008/gga-many-versions-no-clear-gain-lb-0-414`, `kalidenaiarys/gga-visual-cycle-memory-qwen3-8-flash-next`, and `flexonafft/qwen-you-have-10-minutes-gga` alongside existing `data/ref/ozertuu/` and `data/ref/dennis6886/`.

- [ ] **Step 1: Copy pinned references from scratch (or pull via Kaggle CLI) into `data/ref/`**
  Verify all 5 reference notebooks exist and parse as valid JSON with expected cell counts.

---

### Task 2: Create Reproducible `v6` Notebook Builder & Metadata

**Files:**
- Create: `notebooks/v6-hybrid-looks-lab/build_v6_notebook.py`
- Create: `notebooks/v6-hybrid-looks-lab/kernel-metadata.json`
- Generate: `notebooks/v6-hybrid-looks-lab/gga-v6-hybrid-looks-lab.ipynb`

**Interfaces:**
- Consumes: `data/ref/goodpjw2008/gga-many-versions-no-clear-gain-lb-0-414.ipynb` (base B20 cells 8–37), `data/ref/ozertuu/gga-agent-0-429.ipynb` (sample solvers verification), `data/ref/kalidenaiarys/`, `data/ref/dennis6886/`, `data/ref/flexonafft/`.
- Produces:
  - `notebooks/v6-hybrid-looks-lab/gga-v6-hybrid-looks-lab.ipynb` with:
    - Clean `v6` header crediting all upstream authors & listing all feature flags.
    - Config cell (`FULL_COMMIT = True`, `SERVE_AT_S = 13.5 * 60`, `USE_SOLVERS = True`).
    - SGLang cell (`MAXREQ=4`, `CUDAGRAPH_MAXBS=4`, `MAMBA_CACHE=32`, `MEMFRAC=0.94`, `CTX=64*1024`).
    - Backends cell (B2 timing defaults: `PLAN_EVERY_S=15.0`, `ACT_SECONDS=0.25`, `ACT_MAX_TOKENS=56`, `COMMIT_MAX_S=1.5`).
    - Agent cell with all flags (`OURS_FIELDS`, `OURS_DIGIT_KEYS`, `OURS_CTL_RESUME`, `OURS_CTL_QUIET`, `OURS_REFLECT`, `OURS_START_CAP`, `OURS_STALL_FRAME`, `OURS_LOOKS`, `OURS_SAFE_CTL_SWAP`, `OURS_TURN_RACE`, `OURS_MENU_RECOVERY`), `menu_alternative()`, `_turn_already_played()`, `next_entry['source']`, `(plan_view, plan_box, plan_size)` capture, Lab ownership protection (`ctl_owner`, `lab_installed_t`, `lab_looks_t`, `LAB_PROTECT_S = 12.0`), and safe controller swap in `_ctl_advice()`.
    - `lab_worker.py` cell (verbatim B20 sandboxed worker).
    - `LabWorker` + `Lab` cell with adaptive throttling (`LAB_INSTALL_GAP_S = 15.0`, `LAB_EMPTY_GAP_S = 20.0`, `LAB_EMPTY_GAP_LONG_S = 30.0`, `lab_next_ok`, `lab_empty_streak`), `LAB.worker.stop()` on `_new_game`, and `owner='lab'` / `lab_installed_t` / `lab_looks_t` stamping in `_lab_install`.
    - `o1_*` StartStep + `solvers/` + `Dispatch` gated by `USE_SOLVERS`.
    - Embedded offline unit-test cell (`if not RERUN: _run_v6_unit_tests()`) covering all 8 spec tests + 5 Review Focus cases.
    - Serve/Submit cell (`GGAInferenceServer().run()`).
  - `notebooks/v6-hybrid-looks-lab/kernel-metadata.json` pinned to `nguyendanglong0708/gga-v6-hybrid-looks-lab`, verified BYOD Docker SHA, `NvidiaRtxPro6000`, `ozertuu/gga-0-414-sglang-cache-builder`.

- [ ] **Step 1: Write `build_v6_notebook.py` with strict assertions on every patch anchor (fail loud if any upstream anchor is missing)**
- [ ] **Step 2: Write `kernel-metadata.json`**
- [ ] **Step 3: Run `python3 notebooks/v6-hybrid-looks-lab/build_v6_notebook.py` and verify clean notebook generation + AST syntax check of every code cell**

---

### Task 3: Execute Full Offline Unit Test Suite & Review-Focus Verification Locally

**Files:**
- Create: `notebooks/v6-hybrid-looks-lab/test_v6_offline.py` (harness that extracts code cells from `gga-v6-hybrid-looks-lab.ipynb` into a temp working directory, loads `gga/protocol.py` from `data/gga`, mocks `MANAGER` & `BACKGROUND_COACH`, and executes all 8 unit tests + Review Focus tests including real `lab_worker.py` subprocess execution).

**Interfaces:**
- Consumes: `notebooks/v6-hybrid-looks-lab/gga-v6-hybrid-looks-lab.ipynb`, `data/gga/protocol.py`.
- Produces: Hard observed pass/fail verification of all 8 spec tests + all 5 Review Focus cases.

- [ ] **Step 1: Write `test_v6_offline.py` exercising all 8 test groups + 5 Review Focus scenarios**
- [ ] **Step 2: Run `python3 notebooks/v6-hybrid-looks-lab/test_v6_offline.py` — verify 100% pass (fix any failure cleanly in `build_v6_notebook.py`, regenerate, and re-run)**
- [ ] **Step 3: Verify red-green on at least the new v6 guards (confirm flipping `OURS_TURN_RACE=False` / `OURS_MENU_RECOVERY=False` / `OURS_DIGIT_KEYS=False` fails their respective assertions, then restore `True` and re-run)**
- [ ] **Step 4: Commit `notebooks/v6-hybrid-looks-lab/`**

---

### Task 4: Independent Fresh-Subagent Code Review

**Files:**
- Review: `notebooks/v6-hybrid-looks-lab/build_v6_notebook.py`, `notebooks/v6-hybrid-looks-lab/kernel-metadata.json`, `notebooks/v6-hybrid-looks-lab/test_v6_offline.py`, and generated `gga-v6-hybrid-looks-lab.ipynb`.

- [ ] **Step 1: Dispatch fresh `research` subagent to audit `v6` against the spec, Global Constraints, and Kaggle runtime pitfalls (imports, paths, subprocess cleanup, memory leaks, `agent.py` export)**
- [ ] **Step 2: Fix any valid finding, re-run `build_v6_notebook.py` and `test_v6_offline.py`, and commit fixes**

---

### Task 5: Push to Kaggle & Verify Full GPU Smoke Test (`NvidiaRtxPro6000`)

**Files:**
- Update (after GPU verification): `README.md`

- [ ] **Step 1: Push `notebooks/v6-hybrid-looks-lab/` to Kaggle (`kaggle kernels push -p notebooks/v6-hybrid-looks-lab --accelerator NvidiaRtxPro6000`)**
- [ ] **Step 2: Wait for completion & inspect full Kaggle logs (`kaggle kernels status` + `kaggle kernels logs`) verifying: 8/8 offline unit tests passed, SGLang `MAXREQ=4` started < 13.5m, 0 CUDA/KV/import errors, `GGAInferenceServer` served cleanly**
- [ ] **Step 3: Report exact observed results and ask/confirm submission (or submit if clean and requested)**
