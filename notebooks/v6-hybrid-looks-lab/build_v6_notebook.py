#!/usr/bin/env python3
"""Deterministic builder for notebooks/v6-hybrid-looks-lab/gga-v6-hybrid-looks-lab.ipynb.

Assembles the v6 Hybrid B20+ submission notebook from pinned Apache-2.0 upstream references
in data/ref/ with strict anchor assertions, surgical v6 concurrency/safety patches, and an
embedded offline unit-test suite.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
B20_PATH = ROOT / "data/ref/goodpjw2008/gga-many-versions-no-clear-gain-lb-0-414.ipynb"
OUT_PATH = Path(__file__).resolve().parent / "gga-v6-hybrid-looks-lab.ipynb"


def _src(cell: dict) -> str:
    return "".join(cell["source"])


def _set_src(cell: dict, text: str) -> dict:
    c = copy.deepcopy(cell)
    c["source"] = text.splitlines(keepends=True)
    if c["cell_type"] == "code":
        c["outputs"] = []
        c["execution_count"] = None
    return c


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    count = src.count(old)
    assert count == 1, f"Patch anchor {label!r} matched {count} times (expected 1)"
    return src.replace(old, new, 1)


def _patch_config(src: str) -> str:
    src = _replace_once(
        src,
        "FULL_COMMIT = False   # True: start the model server in the commit run too (a full smoke test)",
        "FULL_COMMIT = False   # False: fast commit (SGLang MAXREQ=4 verified in v1 -> 0.389 LB); RERUN=True always launches SGLang\n"
        "USE_SOLVERS = True    # True: Hybrid (4 sample solvers + Generalist AI); False: Pure Generalist",
        "config.FULL_COMMIT",
    )
    return src


def _patch_ctl_sandbox(src: str, *, is_worker: bool = False) -> str:
    """[v6.2] Shared controller sandbox upgrade applied identically to Agent (cell 15) and lab_worker.py (cell 16)."""
    # 1. Expose read-only s.arr / s.prev_arr on CtlState
    src = _replace_once(
        src,
        "    def __init__(self, cur, prev, mem, t, n, last, tracker=None):\n"
        "        self._cur, self._prev, self._cache = cur, prev, {}",
        "    def __init__(self, cur, prev, mem, t, n, last, tracker=None):\n"
        "        self._cur, self._prev, self._cache = cur, prev, {}\n"
        "        _a = _np.asarray(cur, dtype=_np.uint8)\n"
        "        _a.setflags(write=False)\n"
        "        self.arr = _a\n"
        "        if prev is not None:\n"
        "            _p = _np.asarray(prev, dtype=_np.uint8)\n"
        "            _p.setflags(write=False)\n"
        "            self.prev_arr = _p\n"
        "        else:\n"
        "            self.prev_arr = None",
        "sandbox.ctl_state_arr",
    )

    # 2. Allow stripping `import numpy as np` / `import cv2` cleanly in ctl_compile
    src = _replace_once(
        src,
        "_IMPORT_OK = _re.compile(r'^\\s*(import\\s+(math|random)(\\s+as\\s+\\w+)?|from\\s+(math|random)\\s+import\\s+[\\w\\s,*]+)\\s*$')",
        "_IMPORT_OK = _re.compile(r'^\\s*(import\\s+(math|random|numpy|cv2)(\\s+as\\s+\\w+)?|from\\s+(math|random|numpy|cv2)\\s+import\\s+[\\w\\s,*]+)\\s*$')\n\n\n"
        "class _ReadOnlyProxy:\n"
        "    \"\"\"[v6.2] Read-only module proxy for controller sandbox: blocks file/GUI/device I/O.\"\"\"\n"
        "    __slots__ = ('_mod', '_block')\n"
        "    def __init__(self, mod, block):\n"
        "        object.__setattr__(self, '_mod', mod)\n"
        "        object.__setattr__(self, '_block', frozenset(block))\n"
        "    def __getattr__(self, name):\n"
        "        if name.startswith('_') or name in object.__getattribute__(self, '_block'):\n"
        "            raise AttributeError(f'{name} is not allowed in controller sandbox')\n"
        "        return getattr(object.__getattribute__(self, '_mod'), name)\n"
        "    def __setattr__(self, name, value):\n"
        "        raise AttributeError('module proxy is read-only')\n\n"
        "_SAFE_NP = _ReadOnlyProxy(_np, (\n"
        "    'load', 'save', 'savez', 'savez_compressed', 'savetxt', 'loadtxt', 'genfromtxt',\n"
        "    'fromfile', 'memmap', 'open_memmap', 'DataSource', 'testing', 'f2py', 'ctypeslib', 'distutils',\n"
        "))\n"
        "try:\n"
        "    import cv2 as _ctl_cv2_mod\n"
        "    _SAFE_CV2 = _ReadOnlyProxy(_ctl_cv2_mod, (\n"
        "        'imread', 'imwrite', 'imreadmulti', 'imwritemulti', 'imencode', 'imdecode',\n"
        "        'VideoCapture', 'VideoWriter', 'FileStorage', 'haveImageReader', 'haveImageWriter',\n"
        "        'imshow', 'waitKey', 'waitKeyEx', 'namedWindow', 'destroyWindow', 'destroyAllWindows',\n"
        "        'startWindowThread', 'setMouseCallback', 'createTrackbar', 'getTrackbarPos', 'setTrackbarPos',\n"
        "        'pollKey', 'moveWindow', 'resizeWindow', 'setWindowProperty', 'setWindowTitle',\n"
        "    ))\n"
        "except Exception:\n"
        "    _SAFE_CV2 = None",
        "sandbox.import_ok_and_proxies",
    )

    # 3. Expose np and cv2 inside ctl_compile globals
    cond = "True" if is_worker else "OURS_CTL_NP_CV2"
    src = _replace_once(
        src,
        "    g.update({'__builtins__': _SAFE_BUILTINS, 'math': _math, 'random': _random, 'Point': _make_point, 'Blob': Blob})",
        f"    g.update({{'__builtins__': _SAFE_BUILTINS, 'math': _math, 'random': _random, 'Point': _make_point, 'Blob': Blob}})\n"
        f"    if {cond}:\n"
        f"        g['np'] = _SAFE_NP\n"
        f"        if _SAFE_CV2 is not None:\n"
        f"            g['cv2'] = _SAFE_CV2",
        "sandbox.ctl_compile_globals",
    )

    # 4. Add resume_t to Controller.__init__
    src = _replace_once(
        src,
        "    def __init__(self, fn, src, el):\n"
        "        self.fn, self.src = fn, src\n"
        "        self.t0 = self.renewed = el",
        "    def __init__(self, fn, src, el):\n"
        "        self.fn, self.src = fn, src\n"
        "        self.t0 = self.renewed = self.resume_t = el",
        "sandbox.controller_resume_t",
    )
    return src


def _patch_agent(src: str) -> str:
    src = _patch_ctl_sandbox(src, is_worker=False)

    # 1. Add v6 / v6.1 / v6.2 feature flags & stats counters
    src = _replace_once(
        src,
        "OURS_STALL_FRAME = True\n"
        "OURS_STATS = {'reflect': 0, 'ctl_resume': 0, 'ctl_scene_stop': 0, 'fields_rescued': 0}",
        "OURS_STALL_FRAME = True\n"
        "OURS_SAFE_CTL_SWAP = True   # [v6] trial replacement controller on live view before dropping active one\n"
        "OURS_TURN_RACE = True       # [v6] suppress stale Coach re-click after Actor toggle click (kalidenaiarys)\n"
        "OURS_MENU_RECOVERY = True   # [v6] scoped menu-exit note wipe + frozen A-B-A-B loop + 3-fail menu alt (dennis6886)\n"
        "OURS_CTL_PENDING_PRESS = True  # [v6.1] let controller scheduled sequence presses fire (<=0.6s, flexonafft)\n"
        "OURS_TURN_SCENE_GUARD = True   # [v6.1] drop queued turn_ops on BIG_CHANGE so stale clicks never hit new screens\n"
        "OURS_CTL_UNLABELLED = True     # [v6.2] recover single unambiguous unlabelled def control(s) (evgendvorkin)\n"
        "OURS_CTL_RESUME_T = True       # [v6.2] anchor quiet-watchdog to actual resume_t (evgendvorkin)\n"
        "OURS_MELEE_PULSE = True        # [v6.2] release held melee attack after 100ms while preserving movement (lightningv08)\n"
        "OURS_CTL_NP_CV2 = True         # [v6.2] expose read-only np, cv2, s.arr, s.prev_arr in controller & Lab sandbox\n"
        "LAB_PROTECT_S = 12.0        # [v6] protect Lab-installed controller from stale/blind Coach overwrites\n"
        "OURS_STATS = {\n"
        "    'reflect': 0, 'ctl_resume': 0, 'ctl_scene_stop': 0, 'fields_rescued': 0,\n"
        "    'turn_race_blocked': 0, 'turn_scene_dropped': 0, 'ctl_swap_blocked': 0, 'ctl_pending_press': 0,\n"
        "    'lab_ctl_protected': 0, 'lab_looks_protected': 0,\n"
        "    'menu_alt_used': 0, 'menu_notes_wiped': 0,\n"
        "    'ctl_unlabelled_rescued': 0, 'melee_pulse_fires': 0,\n"
        "}",
        "agent.flags",
    )

    # 1b. Add ctl_reply_payload right before ctl_source
    src = _replace_once(
        src,
        "def ctl_source(text):",
        "def ctl_reply_payload(out):\n"
        "    \"\"\"[v6.2 from evgendvorkin] Preserve labelled CODE semantics; also recover one unambiguous Python controller.\"\"\"\n"
        "    s = str(out or '')\n"
        "    m = _re.search(r'(?im)^[ \\t*#]*CODE[ \\t*]*:', s)\n"
        "    if m:\n"
        "        return s[m.end():], False\n"
        "    if not OURS_CTL_UNLABELLED:\n"
        "        return None, False\n"
        "    modes = _re.findall(r'(?im)^[ \\t*#]*MODE[ \\t*]*:[ \\t*]*\\**([^\\r\\n*]+)', s)\n"
        "    live = len(modes) == 1 and _re.match(r'(?i)^(?:live|ctl|real[- ]?time)\\b', modes[0].strip()) is not None\n"
        "    if modes and not live:\n"
        "        return None, False\n"
        "    fences = list(_re.finditer(r'(?ms)^[ \\t]*```(?:python|py)?[ \\t]*\\r?\\n(.*?)^[ \\t]*```[ \\t]*$', s))\n"
        "    if '```' in s:\n"
        "        if len(fences) != 1 or s.count('```') != 2:\n"
        "            return None, False\n"
        "        b = fences[0]\n"
        "        outside = s[:b.start()] + s[b.end():]\n"
        "        if (outside.strip() and not live) or _re.search(r'\\bdef\\s+control\\s*\\(', outside):\n"
        "            return None, False\n"
        "        body = b.group(1)\n"
        "    else:\n"
        "        body = s\n"
        "        if live:\n"
        "            start = _re.search(r'(?m)^def[ \\t]+control[ \\t]*\\(', s)\n"
        "            if not start:\n"
        "                return None, False\n"
        "            body = s[start.start():]\n"
        "    lines = body.splitlines()\n"
        "    lead = min((len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0)\n"
        "    body = '\\n'.join(l[lead:] for l in lines).strip()\n"
        "    if not body or len(body) > CTL_SRC_MAX * 2:\n"
        "        return None, False\n"
        "    try:\n"
        "        tree = _ast.parse(body)\n"
        "    except (SyntaxError, ValueError, RecursionError):\n"
        "        return None, False\n"
        "    top = [n for n in tree.body if isinstance(n, _ast.FunctionDef) and n.name == 'control']\n"
        "    all_controls = [n for n in _ast.walk(tree) if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef)) and n.name == 'control']\n"
        "    if len(top) != 1 or len(all_controls) != 1:\n"
        "        return None, False\n"
        "    return '```python\\n' + body + '\\n```', True\n\n\n"
        "def melee_buttons(info):\n"
        "    \"\"\"[v6.2 from lightningv08] Detect edge-triggered melee attack keys (strictly excluding ammo/stamina/charge games).\"\"\"\n"
        "    text = str((info or {}).get('description', '')).lower()\n"
        "    controls = str((info or {}).get('controls', ''))\n"
        "    if not _re.search(r'\\b(foes?|opponents?|fighters?|brawl\\w*|fight\\w*|melee|knockout|duel|smash|combos?|punch\\w*)\\b', text):\n"
        "        return ()\n"
        "    if (_re.search(r'\\b(ammo|stamina|recharg\\w*|charges?|energy|mana|mana cost|durability)\\b', text + ' ' + controls.lower())\n"
        "            or _re.search(r'\\b(hold|keep|charge)\\b.{0,18}\\b(attack|smash|punch|strike)\\b', controls, _re.I)):\n"
        "        return ()\n"
        "    def named(words):\n"
        "        m = _re.search(r'\\b(?:' + words + r')\\b\\s*(?:with|using|press|via|key|[:=\\-])?\\s*\\[?([A-Za-z])\\b', controls, _re.I)\n"
        "        return m.group(1).lower() if m else None\n"
        "    fast = named('(?:quick |fast |light |normal |basic )?(?:attack|strike|punch)')\n"
        "    heavy = named('(?:heavy |strong |power )(?:attack|smash|strike|kick|punch)|smash')\n"
        "    return tuple(dict.fromkeys(x for x in (fast, heavy) if x))\n\n\n"
        "class MeleePulse:\n"
        "    \"\"\"[v6.2 from lightningv08] Release held melee attack after 100ms while preserving directional movement.\"\"\"\n\n"
        "    def __init__(self, buttons):\n"
        "        self.buttons = tuple(buttons)\n"
        "        self.hold = None\n"
        "        self.last = -1e9\n"
        "        self.fires = 0\n\n"
        "    def apply(self, action, t, keep, allowed):\n"
        "        if not self.buttons or not allowed:\n"
        "            self.hold = None\n"
        "            return action\n"
        "        steps = action.params.get('steps', []) if action.tool == 'sequence' else []\n"
        "        if (len(steps) >= 1 and steps[0].get('duration_ms', 0) >= 170\n"
        "                and all(not p.get('keys') and not p.get('buttons') for p in steps[1:])):\n"
        "            self.hold = (steps[0], t)\n"
        "        elif action.tool != 'skip' or not keep:\n"
        "            self.hold = None\n"
        "        if not self.hold or t - self.hold[1] > 1.24 or t - self.last < 0.16:\n"
        "            return action\n"
        "        step, _ = self.hold\n"
        "        keys = list(step.get('keys', []))\n"
        "        buttons = list(step.get('buttons', []))\n"
        "        attack = 'left' in buttons or any(k.lower() in self.buttons for k in keys)\n"
        "        if not attack:\n"
        "            return action\n"
        "        if any(b != 'left' for b in buttons):\n"
        "            return action\n"
        "        allowed_keys = ('a', 'd', 'w', 's', 'arrowleft', 'arrowright', 'arrowup', 'arrowdown', 'space') + self.buttons\n"
        "        if any(k.lower() not in allowed_keys for k in keys):\n"
        "            return action\n"
        "        base = [k for k in keys if k.lower() not in self.buttons]\n"
        "        if len(base) > 3:\n"
        "            return action\n"
        "        down = dict(step, duration_ms=100)\n"
        "        up = dict(down, keys=base, buttons=[], duration_ms=200)\n"
        "        clear = dict(up, keys=[], duration_ms=0)\n"
        "        self.last = t\n"
        "        self.fires += 1\n"
        "        return type(action)('sequence', {'steps': [down, up, clear]})\n\n\n"
        "def ctl_source(text):",
        "agent.v62_helpers",
    )

    # 2. Add menu_alternative helper right after coach_reads_menu
    src = _replace_once(
        src,
        "def coach_reads_menu(notes):\n"
        "    \"\"\"The coach's latest SCREEN line names a screen that waits for a start / continue input.\"\"\"\n"
        "    screen = next((l for l in (notes or '').splitlines() if l.upper().startswith('SCREEN')), '')\n"
        "    return bool(MENU_SCREEN_RE.search(screen))",
        "def coach_reads_menu(notes):\n"
        "    \"\"\"The coach's latest SCREEN line names a screen that waits for a start / continue input.\"\"\"\n"
        "    screen = next((l for l in (notes or '').splitlines() if l.upper().startswith('SCREEN')), '')\n"
        "    return bool(MENU_SCREEN_RE.search(screen))\n\n\n"
        "def menu_alternative(skey, proposed, history, frozen, menu):\n"
        "    \"\"\"[v6 from dennis6886] If 3 consecutive finished actions on the same frozen menu failed, try an unseen key.\"\"\"\n"
        "    if not menu or frozen < 3 or not skey:\n"
        "        return None\n"
        "    seen, tried = [], set()\n"
        "    for entry in reversed(list(history)[-10:]):\n"
        "        if entry['key'] != skey or entry['active'] >= FROZEN_EPS:\n"
        "            break\n"
        "        tried.add(entry['cmd'])\n"
        "        if entry['change'] is not None:\n"
        "            seen.append(entry['cmd'])\n"
        "    if len(seen) < 3 or (proposed and seen.count(proposed) < 3):\n"
        "        return None\n"
        "    for trial in ('tap Enter', 'tap Space', 'tap ArrowDown; tap Enter'):\n"
        "        if trial != proposed and trial not in tried:\n"
        "            return trial\n"
        "    return None",
        "agent.menu_alternative",
    )

    # 2b. Fix ctl_trial to fail on FIRST error instead of masking earlier frame errors
    src = _replace_once(
        src,
        "        if error:\n"
        "            shadow = Controller(fn, src, t)\n"
        "        elif text:\n"
        "            shadow.last = text\n"
        "        prev = view\n"
        "    return error",
        "        if error:\n"
        "            return error\n"
        "        if text:\n"
        "            shadow.last = text\n"
        "        prev = view\n"
        "    return ''",
        "agent.ctl_trial.first_error",
    )

    # 2c. Tighten TURN_SETTLE_MAX_S from 3.0 -> 2.5s (faster turn cadence on animated boards)
    src = _replace_once(
        src,
        "TURN_SETTLE_MAX_S = 3.0   # screen (3 grid points) or this much longer, before asking the coach again",
        "TURN_SETTLE_MAX_S = 2.5   # [v6.1] screen (3 grid points) or this much longer, before asking the coach again",
        "agent.turn_settle_max",
    )

    # 3. Reset new per-game state in _new_game
    src = _replace_once(
        src,
        "        self.plan_t = None\n"
        "        self.pending_plan = None",
        "        self.plan_t = None\n"
        "        self.plan_view = self.plan_box = self.plan_size = None   # [v6] snapshot for Turn-Race guard\n"
        "        self.pending_plan = None",
        "agent.new_game.plan_view",
    )
    src = _replace_once(
        src,
        "        self.scene_pre_small = None         # [ours] game area just before the change that stopped the controller",
        "        self.scene_pre_small = None         # [ours] game area just before the change that stopped the controller\n"
        "        self.ctl_owner = 'coach'            # [v6] 'coach' | 'lab' ownership of self.ctl\n"
        "        self.lab_installed_t = -1e9         # [v6] game time of last Lab controller install\n"
        "        self.lab_looks_t = -1e9             # [v6] game time of last Lab Looks box update\n"
        "        self._melee_checked = False         # [v6.2] per-game MeleePulse init flag\n"
        "        self.melee_pulse = None             # [v6.2] MeleePulse or None",
        "agent.new_game.lab_ownership",
    )

    # 3b. Initialize MeleePulse once per game in _step
    src = _replace_once(
        src,
        "        self.desc = desc\n"
        "        self.last_elapsed = el",
        "        self.desc = desc\n"
        "        self.last_elapsed = el\n"
        "        if not self._melee_checked and info:\n"
        "            self._melee_checked = True\n"
        "            if OURS_MELEE_PULSE:\n"
        "                _mb = melee_buttons(info)\n"
        "                self.melee_pulse = MeleePulse(_mb) if _mb else None",
        "agent.step.init_melee",
    )

    # 4. Scoped stale-menu note wipe + stale queued turn_ops drop on BIG_CHANGE
    src = _replace_once(
        src,
        "        if delta > BIG_CHANGE:\n"
        "            self.coach_reply_can_act = False\n"
        "            if self.frames and self.steps > 2:",
        "        if delta > BIG_CHANGE:\n"
        "            self.coach_reply_can_act = False\n"
        "            if OURS_TURN_SCENE_GUARD and self.turn_hold and self.turn_ops:\n"
        "                self.turn_ops = None\n"
        "                self.turn_until = el\n"
        "                OURS_STATS['turn_scene_dropped'] += 1\n"
        "            if OURS_MENU_RECOVERY and self.notes and coach_reads_menu(self.notes):\n"
        "                self.notes = ''\n"
        "                OURS_STATS['menu_notes_wiped'] += 1\n"
        "            if self.frames and self.steps > 2:",
        "agent.step.menu_wipe",
    )

    # 4b. Stamp resume_t on OURS_CTL_RESUME flash recovery + pass obs into _ctl_step
    src = _replace_once(
        src,
        "            self.ctl.on, self.ctl.still, self.ctl.renewed = True, 0, max(self.ctl.renewed, el - CTL_MAX_S + 10.0)\n"
        "            self.ctl_cur = self.ctl_prev = None\n"
        "            self.scene_pre_small = None\n"
        "            self.ctl_events.append(f'auto-resume {el:.1f}s (the game area came back)')\n"
        "            OURS_STATS['ctl_resume'] += 1\n"
        "        # The coach's controller plays every grid point between model replies (variant C).\n"
        "        if self.ctl is not None and self.ctl.on:\n"
        "            res = self._ctl_step(frame, el, delta, refused, W, H, skey)\n"
        "            if res is not None:\n"
        "                return res",
        "            self.ctl.on, self.ctl.still, self.ctl.renewed = True, 0, max(self.ctl.renewed, el - CTL_MAX_S + 10.0)\n"
        "            if OURS_CTL_RESUME_T:\n"
        "                self.ctl.resume_t = el\n"
        "            self.ctl_cur = self.ctl_prev = None\n"
        "            self.scene_pre_small = None\n"
        "            self.ctl_events.append(f'auto-resume {el:.1f}s (the game area came back)')\n"
        "            OURS_STATS['ctl_resume'] += 1\n"
        "        # The coach's controller plays every grid point between model replies (variant C).\n"
        "        if self.ctl is not None and self.ctl.on:\n"
        "            res = self._ctl_step(frame, el, delta, refused, W, H, skey, obs)\n"
        "            if res is not None:\n"
        "                return res",
        "agent.step.ctl_obs",
    )

    # 5. Capture plan_view/plan_box/plan_size when dispatching Coach request
    src = _replace_once(
        src,
        "        if need_plan and self.pending_plan is None and BACKGROUND_COACH.available():\n"
        "            self.coach_reply_can_act = True\n"
        "            self.pending_plan = (BACKGROUND_COACH.start(self._plan_request(info, el, refused)), self.game_epoch)\n"
        "            self.plan_t = el",
        "        if need_plan and self.pending_plan is None and BACKGROUND_COACH.available():\n"
        "            self.coach_reply_can_act = True\n"
        "            self.pending_plan = (BACKGROUND_COACH.start(self._plan_request(info, el, refused)), self.game_epoch)\n"
        "            self.plan_t = el\n"
        "            self.plan_view, self.plan_box, self.plan_size = small.copy(), self.box, (W, H)",
        "agent.step.plan_snapshot",
    )

    # 6. Frozen menu 3-failure alternative + safer _last_good guard
    src = _replace_once(
        src,
        "        ops = parse_program(text)\n"
        "        if self.mode == 'act' and not ops and self.frozen < 3:\n"
        "            good = self._last_good()\n"
        "            if good:\n"
        "                ops, self.mode = good, 'repeat'   # no dead turn: keep playing what last moved the screen",
        "        ops = parse_program(text)\n"
        "        if OURS_MENU_RECOVERY and self.frozen >= 3 and self.mode in ('act', 'unstick'):\n"
        "            alt = menu_alternative(skey, fmt_program(ops), self.log, self.frozen, coach_reads_menu(self.notes))\n"
        "            if alt:\n"
        "                ops, self.mode = parse_program(alt), 'unstick'\n"
        "                OURS_STATS['menu_alt_used'] += 1\n"
        "        if self.mode == 'act' and not ops and self.frozen < 3:\n"
        "            good = self._last_good()\n"
        "            if OURS_MENU_RECOVERY and good and (refused or fmt_program(good) in self.noop.get(skey, ())):\n"
        "                good = None\n"
        "            if good:\n"
        "                ops, self.mode = good, 'repeat'   # no dead turn: keep playing what last moved the screen",
        "agent.step.menu_alt_and_last_good",
    )

    # 7. Record 'source': self.mode in _send (mandatory for Turn-Race!)
    src = _replace_once(
        src,
        "        entry = {'t': el, 'cmd': cmd, 'change': None, 'active': 0.0, 'key': skey if ops else None,\n"
        "                 'ops': ops if self.mode in ('act', 'repeat') and ops else None,\n"
        "                 'commit': min(comp.committed_ms / 1000.0, COMMIT_MAX_S) if action.tool == 'sequence' else 0.0}",
        "        entry = {'t': el, 'cmd': cmd, 'change': None, 'active': 0.0, 'key': skey if ops else None,\n"
        "                 'source': self.mode,\n"
        "                 'ops': ops if self.mode in ('act', 'repeat') and ops else None,\n"
        "                 'commit': min(comp.committed_ms / 1000.0, COMMIT_MAX_S) if action.tool == 'sequence' else 0.0}",
        "agent.send.source_tag",
    )

    # 8. Confirmed frozen A-B-A-B alternating loop detection in _looping
    src = _replace_once(
        src,
        "    def _looping(self):\n"
        "        if len(self.log) < 4:\n"
        "            return False\n"
        "        last = list(self.log)[-4:]\n"
        "        same = len({e['cmd'] for e in last}) == 1\n"
        "        changes = [e['change'] for e in last if e['change'] is not None]\n"
        "        return same and bool(changes) and max(changes) < 0.02",
        "    def _looping(self):\n"
        "        if len(self.log) < 4:\n"
        "            return False\n"
        "        last = list(self.log)[-4:]\n"
        "        same = len({e['cmd'] for e in last}) == 1\n"
        "        changes = [e['change'] for e in last if e['change'] is not None]\n"
        "        if same and bool(changes) and max(changes) < 0.02:\n"
        "            return True\n"
        "        if not OURS_MENU_RECOVERY:\n"
        "            return False\n"
        "        a, b, c, d = last\n"
        "        return (self.frozen >= 3 and bool(a['key']) and len({r['key'] for r in last}) == 1\n"
        "                and a['cmd'] == c['cmd'] and b['cmd'] == d['cmd'] and a['cmd'] != b['cmd']\n"
        "                and len(changes) >= 3 and max(changes) < FROZEN_EPS\n"
        "                and max(r['active'] for r in last) < FROZEN_EPS)",
        "agent.looping.abab",
    )

    # 9. Add _turn_already_played and wire it into _turn_advice (kalidenaiarys Turn-Race guard)
    src = _replace_once(
        src,
        "    def _turn_advice(self, fields):\n"
        "        \"\"\"MODE: turns -> the coach's ACT is the only input until its next reply (turn-based games).\"\"\"\n"
        "        mode = re.sub(r'[^a-z]', ' ', fields.get('MODE', '').lower()).split()\n"
        "        ops = parse_program('ACT: ' + fields['ACT']) if fields.get('ACT') else []\n"
        "        busy = self.ctl is not None and self.ctl.on\n"
        "        self.turn_live_prev, self.turn_live = self.turn_live, 0.0\n"
        "        # gwu-1: the coach took 2048 for a turn game (15 moves in 4 min, 620 points against 3268 live);\n"
        "        # the actor's harm in turn games came from blind clicks and drags, so turns needs a mouse move\n"
        "        mouse = any(o.get('op') in ('click', 'clicks', 'drag') or (o.get('op') == 'hold' and o.get('buttons'))\n"
        "                    for o in ops)\n"
        "        if mode and mode[0].startswith('turn') and ops and mouse and not busy:\n"
        "            self.turn_hold, self.turn_ops, self.turn_until = True, ops, None\n"
        "            self.turn_t = self.last_elapsed\n"
        "        else:\n"
        "            self.turn_hold, self.turn_ops, self.turn_until = False, None, None",
        "    def _turn_already_played(self, ops):\n"
        "        \"\"\"[v6 from kalidenaiarys] A delayed Coach click can undo a toggle selection made by Actor.\"\"\"\n"
        "        if not OURS_TURN_RACE or len(ops) != 1 or ops[0].get('op') != 'click' or self.plan_t is None:\n"
        "            return False\n"
        "        ref = self.plan_view\n"
        "        if ref is None or self.prev_small is None or self.plan_box != self.box or self.plan_size is None:\n"
        "            return False\n"
        "        x, y = ops[0]['xy']\n"
        "        for e in reversed(self.log):\n"
        "            if e['t'] < self.plan_t:\n"
        "                break\n"
        "            if not e.get('ops'):\n"
        "                continue\n"
        "            if e.get('source') != 'act' or e.get('change') is None or len(e['ops']) != 1:\n"
        "                return False\n"
        "            last = e['ops'][0]\n"
        "            if last['op'] != 'click' or last.get('b') != ops[0].get('b'):\n"
        "                return False\n"
        "            u, v = last['xy']\n"
        "            if (x - u) ** 2 + (y - v) ** 2 > 14 ** 2:\n"
        "                return False\n"
        "            W, H = self.plan_size\n"
        "            l, t, r, b = self.box or (0, 0, W, H)\n"
        "            cx = int((l + (r - l) * x / 1000) * 96 / W)\n"
        "            cy = int((t + (b - t) * y / 1000) * 54 / H)\n"
        "            diff = np.abs(self.prev_small - ref)\n"
        "            patch = diff[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3]\n"
        "            return bool(patch.size and (patch > 0.12).sum() >= 4\n"
        "                        and patch.mean() > 0.06 + 3 * diff.mean())\n"
        "        return False\n\n"
        "    def _turn_advice(self, fields):\n"
        "        \"\"\"MODE: turns -> the coach's ACT is the only input until its next reply (turn-based games).\"\"\"\n"
        "        mode = re.sub(r'[^a-z]', ' ', fields.get('MODE', '').lower()).split()\n"
        "        ops = parse_program('ACT: ' + fields['ACT']) if fields.get('ACT') else []\n"
        "        busy = self.ctl is not None and self.ctl.on\n"
        "        self.turn_live_prev, self.turn_live = self.turn_live, 0.0\n"
        "        # gwu-1: the coach took 2048 for a turn game (15 moves in 4 min, 620 points against 3268 live);\n"
        "        # the actor's harm in turn games came from blind clicks and drags, so turns needs a mouse move\n"
        "        mouse = any(o.get('op') in ('click', 'clicks', 'drag') or (o.get('op') == 'hold' and o.get('buttons'))\n"
        "                    for o in ops)\n"
        "        if mode and mode[0].startswith('turn') and ops and mouse and not busy:\n"
        "            self.turn_hold, self.turn_ops, self.turn_until = True, ops, None\n"
        "            self.turn_t = self.last_elapsed\n"
        "            if self._turn_already_played(ops):\n"
        "                self.turn_ops = None\n"
        "                self.turn_until = self.last_elapsed\n"
        "                OURS_STATS['turn_race_blocked'] += 1\n"
        "        else:\n"
        "            self.turn_hold, self.turn_ops, self.turn_until = False, None, None",
        "agent.turn_advice",
    )

    # 10. Protect Lab Looks boxes, Lab controller, and stale menu notes inside _read_advice
    src = _replace_once(
        src,
        "        if notes:\n"
        "            self.notes = '\\n'.join(notes)\n"
        "        if OURS_LOOKS:\n"
        "            self._look_advice(out)\n"
        "        if allow_actions:\n"
        "            self._ctl_advice(out)\n"
        "            self._turn_advice(fields)",
        "        if notes and (not OURS_MENU_RECOVERY or allow_actions or not coach_reads_menu('SCREEN: ' + fields.get('SCREEN', ''))):\n"
        "            self.notes = '\\n'.join(notes)\n"
        "        if OURS_LOOKS:\n"
        "            if el < self.lab_looks_t:\n"
        "                if re.search(r'(?im)^[ \\t*#]*OBJECTS[ \\t*]*:', out):\n"
        "                    OURS_STATS['lab_looks_protected'] += 1\n"
        "            else:\n"
        "                self._look_advice(out)\n"
        "        if allow_actions:\n"
        "            now_el = self.last_elapsed if self.last_elapsed != float('inf') else el\n"
        "            lab_prot = (self.ctl is not None and self.ctl.on and self.ctl_owner == 'lab'\n"
        "                        and (el < self.lab_installed_t or now_el - self.lab_installed_t < LAB_PROTECT_S))\n"
        "            _rest, _ = ctl_reply_payload(out)\n"
        "            _is_keep = bool(_rest is not None and 'def control' not in _rest and _rest.strip().lower().startswith('keep'))\n"
        "            if lab_prot and not _is_keep:\n"
        "                if _rest is not None:\n"
        "                    OURS_STATS['lab_ctl_protected'] += 1\n"
        "            else:\n"
        "                self._ctl_advice(out, owner='lab' if (lab_prot and _is_keep) else 'coach')\n"
        "            self._turn_advice(fields)",
        "agent.read_advice.guards",
    )

    # 10b. Add _pending_press + _apply_melee_pulse + resume_t watchdog into _ctl_step
    src = _replace_once(
        src,
        "    # -- coach-written controllers (variant C) ---------------------------------------------------------\n"
        "    def _ctl_step(self, frame, el, delta, refused, W, H, skey):\n"
        "        \"\"\"One controller call; (action, pad) while it plays, None once it has handed back to the actor.\"\"\"\n"
        "        c = self.ctl\n"
        "        why = ('scene change' if delta > BIG_CHANGE else\n"
        "               'input refused: ' + refused[:60] if refused else\n"
        "               'not renewed by the coach' if el - c.renewed > CTL_MAX_S else '')\n"
        "        if not why:\n"
        "            self.ctl_prev, self.ctl_cur = self.ctl_cur, (self.ctl_vnow if self.ctl_vnow is not None\n"
        "                                                        else ctl_view(frame, self.fbox))\n"
        "            c.still = c.still + 1 if ctl_still(self.ctl_cur, self.ctl_prev) else 0\n"
        "            self.frozen, self.win_active = c.still, 0.0\n"
        "            if c.still >= CTL_STILL:\n"
        "                why = 'frozen screen'\n"
        "        if not why:\n"
        "            text, fail = c.call(self.ctl_cur, self.ctl_prev, el, self.ctl_track)\n"
        "            self.mode = 'ctl'\n"
        "            if fail:\n"
        "                if c.errors < CTL_MAX_ERR:\n"
        "                    self.last_action = '[ctl] error: ' + fail[:100]\n"
        "                    return Action('skip'), 0.0\n"
        "                why = 'error: ' + fail\n"
        "            elif text.upper().startswith('DONE'):\n"
        "                why = 'it returned DONE'\n"
        "            elif not text and el - max(c.t0, c.last_t) > (15.0 if OURS_CTL_QUIET else 5.0):\n"
        "                why = 'no command for five seconds'\n"
        "            elif not text or (text == c.last and el - c.last_t < CTL_RESEND_S\n"
        "                              and text.lower().startswith(('hold ', 'keys ', 'move '))\n"
        "                              and len(parse_program(text)) == 1\n"
        "                              and not parse_program(text)[0].get('ms')):\n"
        "                self.last_action = '[ctl] (keep) ' + c.last\n"
        "                return Action('skip'), 0.0\n"
        "            else:\n"
        "                ops = parse_program(text)\n"
        "                if ops:\n"
        "                    if text == c.last and self.run_entry and el + 0.20 < self.commit_until - 0.05:\n"
        "                        self.last_action = '[ctl] (commit) ' + c.last\n"
        "                        return Action('skip'), 0.0\n"
        "                    c.last, c.last_t = text, el\n"
        "                    return self._send(ops, W, H, el, skey), 0.0",
        "    # -- coach-written controllers (variant C) ---------------------------------------------------------\n"
        "    def _pending_press(self, obs, el):\n"
        "        \"\"\"[v6.1 from flexonafft] True if controller's running sequence has an unexecuted press within 0.6 s.\"\"\"\n"
        "        if not OURS_CTL_PENDING_PRESS or obs is None or self.ctl is None:\n"
        "            return False\n"
        "        program = getattr(obs, 'program', None)\n"
        "        frame = getattr(obs, 'frame', None)\n"
        "        if (not program or frame is None or self.last_tool != 'sequence'\n"
        "                or not self.run_entry or self.run_entry['t'] != self.ctl.last_t\n"
        "                or getattr(obs, 'program_left_s', 0) <= 0\n"
        "                or (getattr(obs, 'last_action', None) or {}).get('dropped')):\n"
        "            return False\n"
        "        fps = (obs.info or {}).get('fps', 20)\n"
        "        start = self.commit_until - self.run_entry['commit']\n"
        "        remaining = round((start + 0.6 - el) * fps)\n"
        "        if remaining <= 0:\n"
        "            return False\n"
        "        held = getattr(obs, 'held', None) or program[0]\n"
        "        for step in program[1:]:\n"
        "            if step['start_frame'] > frame + remaining:\n"
        "                break\n"
        "            if (set(step['keys']).difference(held.get('keys', ())) or\n"
        "                    set(step['buttons']).difference(held.get('buttons', ()))):\n"
        "                return True\n"
        "            held = step\n"
        "        return False\n\n"
        "    def _apply_melee_pulse(self, act, el, delta):\n"
        "        if not OURS_MELEE_PULSE or self.melee_pulse is None:\n"
        "            return act\n"
        "        allowed = (self.mode == 'ctl' and self.ctl is not None and self.ctl.on\n"
        "                   and delta <= BIG_CHANGE and 'pending press' not in self.last_action)\n"
        "        amended = self.melee_pulse.apply(act, el, '(keep)' in self.last_action, allowed)\n"
        "        if amended is not act:\n"
        "            OURS_STATS['melee_pulse_fires'] += 1\n"
        "        return amended\n\n"
        "    def _ctl_step(self, frame, el, delta, refused, W, H, skey, obs=None):\n"
        "        \"\"\"One controller call; (action, pad) while it plays, None once it has handed back to the actor.\"\"\"\n"
        "        c = self.ctl\n"
        "        why = ('scene change' if delta > BIG_CHANGE else\n"
        "               'input refused: ' + refused[:60] if refused else\n"
        "               'not renewed by the coach' if el - c.renewed > CTL_MAX_S else '')\n"
        "        if not why:\n"
        "            self.ctl_prev, self.ctl_cur = self.ctl_cur, (self.ctl_vnow if self.ctl_vnow is not None\n"
        "                                                        else ctl_view(frame, self.fbox))\n"
        "            c.still = c.still + 1 if ctl_still(self.ctl_cur, self.ctl_prev) else 0\n"
        "            self.frozen, self.win_active = c.still, 0.0\n"
        "            if c.still >= CTL_STILL:\n"
        "                why = 'frozen screen'\n"
        "        if not why:\n"
        "            if self._pending_press(obs, el):\n"
        "                self.mode = 'ctl'\n"
        "                self.last_action = '[ctl] pending press: ' + c.last\n"
        "                OURS_STATS['ctl_pending_press'] += 1\n"
        "                return Action('skip'), 0.0\n"
        "            text, fail = c.call(self.ctl_cur, self.ctl_prev, el, self.ctl_track)\n"
        "            self.mode = 'ctl'\n"
        "            if fail:\n"
        "                if c.errors < CTL_MAX_ERR:\n"
        "                    self.last_action = '[ctl] error: ' + fail[:100]\n"
        "                    return Action('skip'), 0.0\n"
        "                why = 'error: ' + fail\n"
        "            elif text.upper().startswith('DONE'):\n"
        "                why = 'it returned DONE'\n"
        "            elif not text and el - max(c.t0, c.last_t, c.resume_t if OURS_CTL_RESUME_T else c.t0) > (15.0 if OURS_CTL_QUIET else 5.0):\n"
        "                why = 'no command for five seconds'\n"
        "            elif not text or (text == c.last and el - c.last_t < CTL_RESEND_S\n"
        "                              and text.lower().startswith(('hold ', 'keys ', 'move '))\n"
        "                              and len(parse_program(text)) == 1\n"
        "                              and not parse_program(text)[0].get('ms')):\n"
        "                self.last_action = '[ctl] (keep) ' + c.last\n"
        "                return self._apply_melee_pulse(Action('skip'), el, delta), 0.0\n"
        "            else:\n"
        "                ops = parse_program(text)\n"
        "                if ops:\n"
        "                    if text == c.last and self.run_entry and el + 0.20 < self.commit_until - 0.05:\n"
        "                        self.last_action = '[ctl] (commit) ' + c.last\n"
        "                        return Action('skip'), 0.0\n"
        "                    c.last, c.last_t = text, el\n"
        "                    return self._apply_melee_pulse(self._send(ops, W, H, el, skey), el, delta), 0.0",
        "agent.ctl_step.pending_press",
    )

    # 11. Safe replacement trial + ownership stamping in _ctl_advice
    src = _replace_once(
        src,
        "    def _ctl_advice(self, out):\n"
        "        \"\"\"The coach's CODE field: none / keep / a new controller.\"\"\"\n"
        "        m = re.search(r'(?im)^[ \\t*#]*CODE[ \\t*]*:', out)\n"
        "        if not m:\n"
        "            return\n"
        "        rest = out[m.end():]\n"
        "        head = rest.strip().lower()\n"
        "        el = self.last_elapsed\n"
        "        if 'def control' not in rest:\n"
        "            if head.startswith('keep') and self.ctl is not None:\n"
        "                if not self.ctl.on:\n"
        "                    self.ctl_events.append(f'resume {el:.1f}s')\n"
        "                    self.ctl.still = 0\n"
        "                self.ctl.on, self.ctl.renewed, self.ctl.errors = True, el, 0\n"
        "            elif head.startswith(('none', 'no', 'stop', 'n/a', '-')) and self.ctl is not None:\n"
        "                self._ctl_stop('the coach said none', el)\n"
        "                self.ctl = None\n"
        "            return\n"
        "        code = ctl_source(rest)\n"
        "        fn, err = ctl_compile(code)\n"
        "        if fn is not None and (self.ctl is None or self.ctl.src != code):\n"
        "            t_err = ctl_trial(fn, code, list(self.ctl_samples), self.ctl_track)\n"
        "            if t_err:\n"
        "                fn, err = None, t_err\n"
        "        if fn is None:\n"
        "            self.ctl_note = f'your last controller was rejected: {err}'\n"
        "            self.ctl_events.append(f'reject {el:.1f}s: {err}\\n{code[:1500]}')\n"
        "            return\n"
        "        if self.ctl is not None and self.ctl.src == code:\n"
        "            if not self.ctl.on:\n"
        "                self.ctl_events.append(f'resume {el:.1f}s (same code)')\n"
        "                self.ctl.still = 0\n"
        "            self.ctl.on, self.ctl.renewed, self.ctl.errors = True, el, 0\n"
        "            return\n"
        "        self.ctl = Controller(fn, code, el)\n"
        "        self.ctl_note = ''\n"
        "        self.ctl_cur = self.ctl_prev = None\n"
        "        self.ctl_events.append(f'start {el:.1f}s:\\n{code}')",
        "    def _ctl_advice(self, out, *, owner='coach'):\n"
        "        \"\"\"The coach/lab CODE field (or one unambiguous unlabelled controller), with live trial before replacing.\"\"\"\n"
        "        rest, rescued = ctl_reply_payload(out)\n"
        "        if rest is None:\n"
        "            return\n"
        "        head = rest.strip().lower()\n"
        "        el = self.last_elapsed\n"
        "        if 'def control' not in rest:\n"
        "            if head.startswith('keep') and self.ctl is not None:\n"
        "                if not self.ctl.on:\n"
        "                    self.ctl_events.append(f'resume {el:.1f}s')\n"
        "                    self.ctl.still = 0\n"
        "                    if OURS_CTL_RESUME_T:\n"
        "                        self.ctl.resume_t = el\n"
        "                self.ctl.on, self.ctl.renewed, self.ctl.errors = True, el, 0\n"
        "            elif head.startswith(('none', 'no', 'stop', 'n/a', '-')) and self.ctl is not None:\n"
        "                self._ctl_stop('the coach said none', el)\n"
        "                self.ctl = None\n"
        "                self.ctl_owner = 'coach'\n"
        "            return\n"
        "        code = ctl_source(rest)\n"
        "        fn, err = ctl_compile(code)\n"
        "        replacing_active = self.ctl is not None and self.ctl.on and self.ctl.src != code\n"
        "        if fn is not None and (self.ctl is None or self.ctl.src != code):\n"
        "            t_err = ctl_trial(fn, code, list(self.ctl_samples), self.ctl_track)\n"
        "            if t_err:\n"
        "                fn, err = None, t_err\n"
        "            elif OURS_SAFE_CTL_SWAP and replacing_active and self.ctl_vnow is not None:\n"
        "                trial = Controller(fn, code, el)\n"
        "                t_text, t_err = trial.call(self.ctl_vnow, None, el, self.ctl_track)\n"
        "                if not t_err and t_text and not t_text.upper().startswith('DONE') and not parse_program(t_text):\n"
        "                    t_err = 'unreadable command ' + repr(t_text[:60])\n"
        "                if t_err:\n"
        "                    fn, err = None, t_err\n"
        "                else:\n"
        "                    fn, err = ctl_compile(code)\n"
        "        if fn is None:\n"
        "            if replacing_active:\n"
        "                OURS_STATS['ctl_swap_blocked'] += 1\n"
        "            self.ctl_note = f'your last controller was rejected: {err}'\n"
        "            self.ctl_events.append(f'reject {el:.1f}s: {err}\\n{code[:1500]}')\n"
        "            return\n"
        "        if rescued:\n"
        "            OURS_STATS['ctl_unlabelled_rescued'] += 1\n"
        "        if self.ctl is not None and self.ctl.src == code:\n"
        "            if not self.ctl.on:\n"
        "                self.ctl_events.append(f'resume {el:.1f}s (same code)')\n"
        "                self.ctl.still = 0\n"
        "                if OURS_CTL_RESUME_T:\n"
        "                    self.ctl.resume_t = el\n"
        "            self.ctl.on, self.ctl.renewed, self.ctl.errors = True, el, 0\n"
        "            self.ctl_owner = owner\n"
        "            return\n"
        "        self.ctl = Controller(fn, code, el)\n"
        "        self.ctl_owner = owner\n"
        "        self.ctl_note = ''\n"
        "        self.ctl_cur = self.ctl_prev = None\n"
        "        self.ctl_events.append(f'start {el:.1f}s ({owner}):\\n{code}')",
        "agent.ctl_advice",
    )

    return src


def _patch_lab(src: str) -> str:
    # 1. Add adaptive cooldown constants + mention read-only np/cv2/s.arr in SYSTEM_LAB
    src = _replace_once(
        src,
        "LAB_GAP_S = 5.0            # game seconds between two rounds",
        "LAB_GAP_S = 5.0            # baseline minimum gap\n"
        "LAB_INSTALL_GAP_S = 15.0   # [v6] cooldown after installing a Lab controller\n"
        "LAB_EMPTY_GAP_S = 20.0     # [v6] cooldown after an empty/stale/refused Lab round (prevents SCORE:? thrashing)\n"
        "LAB_EMPTY_GAP_LONG_S = 30.0  # [v6] stepped backoff after >=2 consecutive empty/refused rounds",
        "lab.constants",
    )
    src = _replace_once(
        src,
        "    \"of the last seconds of play and a Python tool.\\n\\n\" + COMMANDS + \"\\n\" + _lab_ctl_doc + _lab_obj_doc +",
        "    \"of the last seconds of play and a Python tool.\\n\\n\" + COMMANDS + \"\\n\" + _lab_ctl_doc + _lab_obj_doc +\n"
        "    \"\\nControllers may also use np, cv2 (read-only), and s.arr / s.prev_arr (H x W x 3 uint8 RGB views) when colour/Looks queries are not enough.\" +",
        "lab.system_np_cv2",
    )

    # 1b. Thread-safe LabWorker with lock + non-blocking stop_if_idle
    src = _replace_once(
        src,
        "class LabWorker:\n"
        "    \"\"\"The helper process with the recording; killed and restarted when a call takes too long.\"\"\"\n\n"
        "    def __init__(self):\n"
        "        self.p = None\n\n"
        "    def _start(self):\n"
        "        env = dict(os.environ, PYTHONPATH=os.pathsep.join([p for p in sys.path if p]))\n"
        "        self.p = subprocess.Popen([sys.executable, '-u', LAB_WORKER_FILE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,\n"
        "                                  stderr=subprocess.DEVNULL, env=env)\n\n"
        "    def stop(self):\n"
        "        if self.p is not None:\n"
        "            with contextlib.suppress(Exception):\n"
        "                self.p.kill()\n"
        "                self.p.wait(2)\n"
        "        self.p = None\n\n"
        "    def _read(self, k, deadline):\n"
        "        out = b''\n"
        "        while len(out) < k:\n"
        "            left = deadline - time.time()\n"
        "            if left <= 0 or not select.select([self.p.stdout], [], [], left)[0]:\n"
        "                raise TimeoutError('took too long')\n"
        "            chunk = os.read(self.p.stdout.fileno(), k - len(out))\n"
        "            if not chunk:\n"
        "                raise EOFError('the tool process ended')\n"
        "            out += chunk\n"
        "        return out\n\n"
        "    def call(self, op, arg, timeout=10.0):\n"
        "        if self.p is None or self.p.poll() is not None:\n"
        "            self._start()\n"
        "            timeout += 8.0\n"
        "        try:\n"
        "            body = pickle.dumps((op, arg))\n"
        "            self.p.stdin.write(struct.pack('>I', len(body)) + body)\n"
        "            self.p.stdin.flush()\n"
        "            end = time.time() + timeout\n"
        "            return pickle.loads(self._read(struct.unpack('>I', self._read(4, end))[0], end))\n"
        "        except Exception:\n"
        "            OURS_STATS['lab_restarts'] += 1\n"
        "            self.stop()\n"
        "            raise",
        "class LabWorker:\n"
        "    \"\"\"The helper process with the recording; thread-safe, killed and restarted when a call takes too long.\"\"\"\n\n"
        "    def __init__(self):\n"
        "        self.p = None\n"
        "        self._lock = threading.Lock()\n\n"
        "    def _start(self):\n"
        "        env = dict(os.environ, PYTHONPATH=os.pathsep.join([p for p in sys.path if p]))\n"
        "        self.p = subprocess.Popen([sys.executable, '-u', LAB_WORKER_FILE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,\n"
        "                                  stderr=subprocess.DEVNULL, env=env)\n\n"
        "    def _stop_unlocked(self):\n"
        "        if self.p is not None:\n"
        "            with contextlib.suppress(Exception):\n"
        "                self.p.kill()\n"
        "                self.p.wait(2)\n"
        "        self.p = None\n\n"
        "    def stop(self):\n"
        "        with self._lock:\n"
        "            self._stop_unlocked()\n\n"
        "    def stop_if_idle(self):\n"
        "        \"\"\"[v6] Non-blocking stop for main thread: never races an in-flight worker.call() or blocks step().\"\"\"\n"
        "        if not self._lock.acquire(blocking=False):\n"
        "            return False\n"
        "        try:\n"
        "            self._stop_unlocked()\n"
        "            return True\n"
        "        finally:\n"
        "            self._lock.release()\n\n"
        "    def _read(self, k, deadline):\n"
        "        out = b''\n"
        "        while len(out) < k:\n"
        "            left = deadline - time.time()\n"
        "            if left <= 0 or not select.select([self.p.stdout], [], [], left)[0]:\n"
        "                raise TimeoutError('took too long')\n"
        "            chunk = os.read(self.p.stdout.fileno(), k - len(out))\n"
        "            if not chunk:\n"
        "                raise EOFError('the tool process ended')\n"
        "            out += chunk\n"
        "        return out\n\n"
        "    def call(self, op, arg, timeout=10.0):\n"
        "        with self._lock:\n"
        "            if self.p is None or self.p.poll() is not None:\n"
        "                self._start()\n"
        "                timeout += 8.0\n"
        "            try:\n"
        "                body = pickle.dumps((op, arg))\n"
        "                self.p.stdin.write(struct.pack('>I', len(body)) + body)\n"
        "                self.p.stdin.flush()\n"
        "                end = time.time() + timeout\n"
        "                return pickle.loads(self._read(struct.unpack('>I', self._read(4, end))[0], end))\n"
        "            except Exception:\n"
        "                OURS_STATS['lab_restarts'] += 1\n"
        "                self._stop_unlocked()\n"
        "                raise",
        "lab.worker.lock",
    )

    # 1c. Add epoch cancellation & clean trailing-user rollback in Lab
    src = _replace_once(
        src,
        "    def __init__(self, url, model):\n"
        "        self.b, self.worker = FlashNextBackend(url, model), LabWorker()\n"
        "        self.pool = ThreadPoolExecutor(max_workers=1)\n\n"
        "    def start(self, convo, frames, images, text, views=(), items=None):\n"
        "        return self.pool.submit(self._round, convo, frames, images, text, views, items or {})",
        "    def __init__(self, url, model):\n"
        "        self.b, self.worker = FlashNextBackend(url, model), LabWorker()\n"
        "        self.pool = ThreadPoolExecutor(max_workers=1)\n"
        "        self.epoch = 0\n"
        "        self._stop_after_round = False\n\n"
        "    def cancel_for_new_game(self):\n"
        "        self.epoch += 1\n"
        "        if not self.worker.stop_if_idle():\n"
        "            self._stop_after_round = True\n\n"
        "    def start(self, convo, frames, images, text, views=(), items=None):\n"
        "        return self.pool.submit(self._round, convo, frames, images, text, views, items or {}, self.epoch)",
        "lab.epoch.init",
    )
    src = _replace_once(
        src,
        "    def _round(self, convo, frames, images, text, views, items):\n"
        "        t0, tested, named = time.time(), None, {}\n"
        "        reload = lambda: (self._load(frames, views, items), named and self.worker.call('name', named, 12.0))\n"
        "        OURS_STATS['lab_rounds'] += 1\n"
        "        try:\n"
        "            self._load(frames, views, items)\n"
        "            convo['messages'].append({'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': self.b._data_url(im)}} for im in images]\n"
        "                                      + [{'type': 'text', 'text': text}]})\n"
        "            for k in range(LAB_STEPS):\n"
        "                out = self._turn(convo, k == LAB_STEPS - 1)",
        "    def _round(self, convo, frames, images, text, views, items, my_epoch):\n"
        "        t0, tested, named = time.time(), None, {}\n"
        "        msg_len = len(convo['messages'])\n"
        "        completed = False\n"
        "        def _cancelled():\n"
        "            return self.epoch != my_epoch\n"
        "        def reload():\n"
        "            if _cancelled():\n"
        "                return\n"
        "            self._load(frames, views, items)\n"
        "            if named and not _cancelled():\n"
        "                self.worker.call('name', named, 12.0)\n"
        "        OURS_STATS['lab_rounds'] += 1\n"
        "        try:\n"
        "            if _cancelled():\n"
        "                return None\n"
        "            self._load(frames, views, items)\n"
        "            if _cancelled():\n"
        "                return None\n"
        "            convo['messages'].append({'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': self.b._data_url(im)}} for im in images]\n"
        "                                      + [{'type': 'text', 'text': text}]})\n"
        "            for k in range(LAB_STEPS):\n"
        "                if _cancelled():\n"
        "                    return None\n"
        "                out = self._turn(convo, k == LAB_STEPS - 1)\n"
        "                if _cancelled():\n"
        "                    return None",
        "lab.round.cancel",
    )
    src = _replace_once(
        src,
        "            return (tested, named) if tested else None\n"
        "        finally:\n"
        "            OURS_STATS['lab_seconds'] += time.time() - t0",
        "            completed = True\n"
        "            return (tested, named) if tested else None\n"
        "        finally:\n"
        "            if not completed:\n"
        "                del convo['messages'][msg_len:]\n"
        "            if self._stop_after_round or self.epoch != my_epoch:\n"
        "                self._stop_after_round = False\n"
        "                self.worker.stop()\n"
        "            OURS_STATS['lab_seconds'] += time.time() - t0",
        "lab.round.finally",
    )

    # 2. Cancel/stop worker cleanly on _lab_new_game and reset v6 state
    src = _replace_once(
        src,
        "def _lab_new_game(self):\n"
        "    _lab_new_game0(self)\n"
        "    self.lab_rec = deque(maxlen=LAB_REC)     # (t, small uint8 view, running command) of the current scene\n"
        "    self.lab_views = deque(maxlen=LAB_VIEWS) # (t, larger picture) for the named objects\n"
        "    self.lab_snap = None                     # the picture the lab's boxes refer to\n"
        "    self.lab_fut = None                      # (future, game epoch, start time, controller source at the start)\n"
        "    self.lab_t = -1e9\n"
        "    self.lab_convo = {'messages': [], 'tokens': 0}\n"
        "    self.lab_last_info = {}\n"
        "    self.lab_hold = None                     # a tested controller that waits for the coach's new one to get its chance\n"
        "    self.lab_led = []                        # [source, who, t0, t1, score at the start, best score]\n"
        "    self.lab_read, self.lab_rise = None, 0.0 # last score reading (t, value) and when a reading last went up",
        "def _lab_new_game(self):\n"
        "    _lab_new_game0(self)\n"
        "    LAB.cancel_for_new_game()                # [v6] thread-safe cancellation & non-blocking worker stop\n"
        "    self.lab_rec = deque(maxlen=LAB_REC)     # (t, small uint8 view, running command) of the current scene\n"
        "    self.lab_views = deque(maxlen=LAB_VIEWS) # (t, larger picture) for the named objects\n"
        "    self.lab_snap = None                     # the picture the lab's boxes refer to\n"
        "    self.lab_fut = None                      # (future, game epoch, start time, controller source at the start)\n"
        "    self.lab_t = -1e9\n"
        "    self.lab_next_ok = 0.0                   # [v6] adaptive cooldown gate\n"
        "    self.lab_empty_streak = 0                # [v6] consecutive empty/refused/errored Lab rounds\n"
        "    self.lab_convo = {'messages': [], 'tokens': 0}\n"
        "    self.lab_last_info = {}\n"
        "    self.lab_hold = None                     # a tested controller that waits for the coach's new one to get its chance\n"
        "    self.lab_led = []                        # [source, who, t0, t1, score at the start, best score]\n"
        "    self.lab_read, self.lab_rise = None, 0.0 # last score reading (t, value) and when a reading last went up",
        "lab.new_game",
    )

    # 3. Reset empty streak when score rises
    src = _replace_once(
        src,
        "        if self.lab_read is not None and val > self.lab_read[1]:\n"
        "            self.lab_rise = el",
        "        if self.lab_read is not None and val > self.lab_read[1]:\n"
        "            self.lab_rise = el\n"
        "            self.lab_empty_streak = 0",
        "lab.ledger.reset_streak",
    )

    # 4. Enforce adaptive cooldown in _lab_due
    src = _replace_once(
        src,
        "def _lab_due(self, el):\n"
        "    if self.turn_hold or not self.notes or len(self.lab_rec) < LAB_MIN_FRAMES or el - self.lab_t < LAB_GAP_S or coach_reads_menu(self.notes) \\\n"
        "            or el - self.lab_rise < LAB_STALL_S:\n"
        "        return False",
        "def _lab_due(self, el):\n"
        "    if (self.turn_hold or not self.notes or len(self.lab_rec) < LAB_MIN_FRAMES\n"
        "            or el - self.lab_t < LAB_GAP_S or el < self.lab_next_ok\n"
        "            or coach_reads_menu(self.notes) or el - self.lab_rise < LAB_STALL_S):\n"
        "        return False",
        "lab.due.cooldown",
    )

    # 5. Stamp ownership, Looks timestamp (only if non-empty), and adaptive cooldown in _lab_install
    src = _replace_once(
        src,
        "def _lab_install(self, src, el):\n"
        "    before = self.ctl\n"
        "    src, named, snap = src\n"
        "    for n, box in named.items() if snap is not None else ():       # the lab's own boxes: learn them from the picture it saw\n"
        "        try:\n"
        "            res = self.looks.learn(n, snap[:3] + ({},), box)        # ({}: it has checked the tracking, so its box wins)\n"
        "            self.ctl_events.append(f'lab object {el:.1f}s {n} at {box}: {res}')\n"
        "        except Exception as e:\n"
        "            print('lab look error:', repr(e)[:160])\n"
        "    self._ctl_advice('CODE:\\n```python\\n' + src + '\\n```')     # the same compile + dry-run checks as the coach's code\n"
        "    if self.ctl is not None and self.ctl is not before:\n"
        "        OURS_STATS['lab_installed'] += 1\n"
        "        self.ctl_events.append(f'lab installed {el:.1f}s')\n"
        "        _lab_ledger(self, el)                                   # closes the old entry\n"
        "        _lab_ledger(self, el, 'lab')\n"
        "        if self.lab_led and self.lab_led[-1][0] == src:\n"
        "            self.lab_led[-1][1] = 'lab'\n"
        "    elif self.ctl is not None and self.ctl.src == before.src == ctl_source(src):\n"
        "        OURS_STATS['lab_kept'] += 1                             # the controller that already plays\n"
        "    else:\n"
        "        OURS_STATS['lab_refused'] += 1",
        "def _lab_install(self, src, el):\n"
        "    before = self.ctl\n"
        "    src, named, snap = src\n"
        "    learned_any = False\n"
        "    for n, box in named.items() if snap is not None else ():       # the lab's own boxes: learn them from the picture it saw\n"
        "        try:\n"
        "            res = self.looks.learn(n, snap[:3] + ({},), box)        # ({}: it has checked the tracking, so its box wins)\n"
        "            if res != 'empty':\n"
        "                learned_any = True\n"
        "            self.ctl_events.append(f'lab object {el:.1f}s {n} at {box}: {res}')\n"
        "        except Exception as e:\n"
        "            print('lab look error:', repr(e)[:160])\n"
        "    if learned_any:\n"
        "        self.lab_looks_t = el\n"
        "    self._ctl_advice('CODE:\\n```python\\n' + src + '\\n```', owner='lab')\n"
        "    if self.ctl is not None and self.ctl is not before:\n"
        "        OURS_STATS['lab_installed'] += 1\n"
        "        self.lab_installed_t = el\n"
        "        self.lab_empty_streak = 0\n"
        "        self.lab_next_ok = el + LAB_INSTALL_GAP_S\n"
        "        self.ctl_events.append(f'lab installed {el:.1f}s')\n"
        "        _lab_ledger(self, el)                                   # closes the old entry\n"
        "        _lab_ledger(self, el, 'lab')\n"
        "        if self.lab_led and self.lab_led[-1][0] == src:\n"
        "            self.lab_led[-1][1] = 'lab'\n"
        "    elif self.ctl is not None and before is not None and self.ctl.src == before.src == ctl_source(src):\n"
        "        OURS_STATS['lab_kept'] += 1                             # the controller that already plays\n"
        "        self.lab_next_ok = el + LAB_INSTALL_GAP_S\n"
        "    else:\n"
        "        OURS_STATS['lab_refused'] += 1\n"
        "        self.lab_empty_streak += 1\n"
        "        self.lab_next_ok = el + (LAB_EMPTY_GAP_LONG_S if self.lab_empty_streak >= 2 else LAB_EMPTY_GAP_S)",
        "lab.install",
    )

    # 6. Guard fut.result() exceptions + apply adaptive backoff on error/empty/stale/expired hold + reset streak on crop reset
    src = _replace_once(
        src,
        "    if self.lab_fut is not None and self.lab_fut[0].done():\n"
        "        fut, epoch, t_req, src0 = self.lab_fut\n"
        "        self.lab_fut, self.lab_t = None, el\n"
        "        src = fut.result()\n"
        "        if not src:\n"
        "            OURS_STATS['lab_empty'] += 1\n"
        "        elif epoch != self.game_epoch or el - t_req > LAB_STALE_S or self.turn_hold:\n"
        "            OURS_STATS['lab_stale'] += 1\n"
        "        else:\n"
        "            self.lab_hold = ((*src, self.lab_snap), src0, el)\n"
        "    if self.lab_hold is not None:\n"
        "        src, src0, t_done = self.lab_hold\n"
        "        c = self.ctl\n"
        "        if self.turn_hold or el - t_done > 30.0:\n"
        "            self.lab_hold = None\n"
        "            OURS_STATS['lab_stale'] += 1",
        "    if self.lab_fut is not None and self.lab_fut[0].done():\n"
        "        fut, epoch, t_req, src0 = self.lab_fut\n"
        "        self.lab_fut, self.lab_t = None, el\n"
        "        try:\n"
        "            src = fut.result()\n"
        "        except Exception as e:\n"
        "            OURS_STATS['lab_errors'] += 1\n"
        "            self.lab_empty_streak += 1\n"
        "            self.lab_next_ok = el + (LAB_EMPTY_GAP_LONG_S if self.lab_empty_streak >= 2 else LAB_EMPTY_GAP_S)\n"
        "            self.lab_convo = {'messages': [], 'tokens': 0}\n"
        "            print('lab round error:', repr(e)[:200])\n"
        "            src = None\n"
        "        else:\n"
        "            if not src:\n"
        "                OURS_STATS['lab_empty'] += 1\n"
        "                self.lab_empty_streak += 1\n"
        "                self.lab_next_ok = el + (LAB_EMPTY_GAP_LONG_S if self.lab_empty_streak >= 2 else LAB_EMPTY_GAP_S)\n"
        "            elif epoch != self.game_epoch or el - t_req > LAB_STALE_S or self.turn_hold:\n"
        "                OURS_STATS['lab_stale'] += 1\n"
        "                self.lab_next_ok = el + LAB_EMPTY_GAP_S\n"
        "            else:\n"
        "                self.lab_hold = ((*src, self.lab_snap), src0, el)\n"
        "    if self.lab_hold is not None:\n"
        "        src, src0, t_done = self.lab_hold\n"
        "        c = self.ctl\n"
        "        if self.turn_hold or el - t_done > 30.0:\n"
        "            self.lab_hold = None\n"
        "            OURS_STATS['lab_stale'] += 1\n"
        "            self.lab_next_ok = el + LAB_EMPTY_GAP_S",
        "lab.tick.backoff",
    )
    src = _replace_once(
        src,
        "                if self.lab_rec and (self.lab_rec[-1][1].shape != v.shape or el - self.lab_rec[-1][0] > 3.0):\n"
        "                    self.lab_rec.clear()     # the crop changed or frames are missing: start a new recording\n"
        "                    self.lab_views.clear()",
        "                if self.lab_rec and (self.lab_rec[-1][1].shape != v.shape or el - self.lab_rec[-1][0] > 3.0):\n"
        "                    self.lab_rec.clear()     # the crop changed or frames are missing: start a new recording\n"
        "                    self.lab_views.clear()\n"
        "                    self.lab_empty_streak = 0",
        "lab.step.reset_streak",
    )

    return src


def _patch_dispatch(src: str) -> str:
    return _replace_once(
        src,
        "from solvers.dispatch import Agent as Dispatch\n\n"
        "StartStepAgent = Agent\n\n\n"
        "class Agent(Dispatch):\n"
        "    \"\"\"Sample games -> scripted solver; every other game -> start step + MODEL_AGENT.\"\"\"\n"
        "    def __init__(self):\n"
        "        super().__init__(fallback=StartStepAgent())",
        "from solvers.dispatch import Agent as Dispatch\n\n"
        "StartStepAgent = Agent\n\n"
        "if USE_SOLVERS:\n"
        "    class Agent(Dispatch):\n"
        "        \"\"\"Sample games -> scripted solver; every other game -> start step + MODEL_AGENT.\"\"\"\n"
        "        def __init__(self):\n"
        "            super().__init__(fallback=StartStepAgent())\n"
        "else:\n"
        "    Agent = StartStepAgent",
        "dispatch.USE_SOLVERS",
    )


def _patch_serve(src: str) -> str:
    return _replace_once(
        src,
        "if RERUN or FULL_COMMIT:\n"
        "    MANAGER.wait_until(SERVE_AT_S)\n"
        "print(f'serving at {time.time() - NOTEBOOK_START_TIME:.0f}s, model={MANAGER.state}')",
        "if RERUN or FULL_COMMIT:\n"
        "    MANAGER.wait_until(SERVE_AT_S)\n"
        "print(f'serving at {time.time() - NOTEBOOK_START_TIME:.0f}s, model={MANAGER.state}')\n"
        "if FULL_COMMIT and not RERUN:\n"
        "    # Live GPU sanity check on an unknown game brief (since asteroid_capitalist routes to pixel solver)\n"
        "    _live_ok = MANAGER.ready()\n"
        "    print(f'[v6 commit smoke] MANAGER.ready()={_live_ok}')\n"
        "    if not _live_ok:\n"
        "        show_log_tail()\n"
        "        raise RuntimeError('FULL_COMMIT smoke test failed: SGLang server did not become ready')\n"
        "    import io as _io\n"
        "    from PIL import Image as _Img\n"
        "    from gga.protocol import Observation as _Obs, tools as _gga_tools\n"
        "    _probe = QwenAgent()\n"
        "    _buf = _io.BytesIO()\n"
        "    _Img.new('RGB', (640, 360), (20, 30, 40)).save(_buf, format='JPEG')\n"
        "    _obs = _Obs(image=_buf.getvalue(), elapsed_s=0.2,\n"
        "                info={'description': 'Dodge falling blocks using arrows', 'controls': 'ArrowLeft ArrowRight',\n"
        "                      'width': 640, 'height': 360, 'fps': 20, 'grid_frames': 4, 'remaining_s': 599.8})\n"
        "    _t0 = time.time()\n"
        "    _act = _probe.step(_obs, _gga_tools(640, 360))\n"
        "    print(f'[v6 commit smoke] live QwenAgent step={_act.tool} ({time.time() - _t0:.2f}s) last={_probe.last_action}')\n"
        "    if BACKGROUND_COACH.current is not None:\n"
        "        _tc = time.time()\n"
        "        _coach_out = BACKGROUND_COACH.current.result(timeout=60)\n"
        "        print(f'[v6 commit smoke] live Coach reply ({time.time() - _tc:.2f}s, {len(_coach_out or \"\")} chars): {( _coach_out or \"\" ).splitlines()[:2]}')\n"
        "    _probe.reset_game()",
        "serve.commit_smoke",
    )


OFFLINE_TEST_CELL = r'''# ---- v6 Offline Unit Tests (runs automatically when not RERUN) ----------------------------------------
def _run_v6_unit_tests():
    import io as _io
    import numpy as _np
    from PIL import Image as _Img
    from gga.protocol import Observation as _Obs, tools as _gga_tools

    # 1. Digit-key parser (OURS_DIGIT_KEYS)
    ops_42 = parse_program('tap 4 2')
    assert ops_42 == [{'op': 'tap', 'key': 'Digit4', 'n': 2}], f'bad tap 4 2: {ops_42}'
    ops_1 = parse_program('tap 1')
    assert ops_1 == [{'op': 'tap', 'key': 'Digit1', 'n': 1}], f'bad tap 1: {ops_1}'
    ops_w = parse_program('hold w 500')
    assert ops_w and ops_w[0]['op'] == 'hold' and ops_w[0]['keys'] == ['w'], f'bad hold w: {ops_w}'

    # 2. Fields & REFLECT rescue (OURS_FIELDS / OURS_REFLECT)
    a = QwenAgent()
    a.last_elapsed = 10.0
    a._read_advice(
        '**screen**: Level 1 active\n**score**: 120\n**reflect**: hit laser; dodge earlier\n**plan**: move left',
        10.0, allow_actions=False,
    )
    assert 'Level 1 active' in a.notes, f'bold SCREEN not rescued: {a.notes}'
    assert any('hit laser' in r for _, r in a.reflections), f'REFLECT not stored: {a.reflections}'

    # 3. Looks appearance tracker (OURS_LOOKS)
    def _make_scene(px, py):
        arr = _np.full((180, 320, 3), (25, 35, 50), dtype=_np.uint8)
        arr[::12, :, :] = (32, 42, 58)
        arr[py - 10:py + 10, px - 10:px + 10] = (240, 200, 30)
        arr[py - 4:py + 4, px - 4:px + 4] = (255, 50, 50)
        return _Img.fromarray(arr)

    lk = Looks()
    tr = CtlTracker()
    tr.looks = lk
    f0 = _make_scene(80, 90)
    lk.update(look_view(f0), 1.0)
    snap0 = lk.snapshot()
    parsed_boxes = look_names(
        f'player {int((80 - 10) * 1000 / 320)} {int((90 - 10) * 1000 / 180)} '
        f'{int((80 + 10) * 1000 / 320)} {int((90 + 10) * 1000 / 180)}'
    )
    assert 'player' in parsed_boxes, f'look_names failed: {parsed_boxes}'
    res = lk.learn('player', snap0, parsed_boxes['player'])
    assert res in ('new', 'same', 'moved'), f'unexpected Looks.learn result: {res}'
    f1 = _make_scene(210, 110)
    lk.update(look_view(f1), 1.4)
    st = CtlState(ctl_view(f1), ctl_view(f0), {}, 1.4, 1, '', tracker=tr)
    seen = st.see('player')
    assert seen is not None, 'CtlState.see("player") failed to track moved sprite'
    exp_x, exp_y = 210 * 1000 / 320, 110 * 1000 / 180
    assert abs(seen.x - exp_x) < 40 and abs(seen.y - exp_y) < 40, f'Looks off target: {seen} vs ({exp_x:.0f},{exp_y:.0f})'

    # 4. LabWorker subprocess analyze + replay + REAL TimeoutError kill/restart recovery (Review Focus #5)
    v0 = ctl_view(f0).astype(_np.uint8)
    v1 = ctl_view(f1).astype(_np.uint8)
    frames = [(0.2 * i, v0 if i % 2 == 0 else v1, 'hold d') for i in range(12)]
    w = LabWorker()
    try:
        loaded = w.call('load', {'frames': frames, 'views': [], 'items': {}}, timeout=10.0)
        assert loaded == 12, f'lab load failed: {loaded}'
        pid1 = w.p.pid
        an_out = w.call('analyze', 'print(n)', timeout=10.0)
        assert '12' in str(an_out), f'lab analyze failed: {an_out!r}'
        ok, msg, src_ok = w.call('replay', 'def control(s):\n    return "hold d"\n', timeout=10.0)
        assert ok and 'def control' in src_ok, f'valid lab replay failed: {(ok, msg)}'
        # Trigger a REAL TimeoutError inside C-level numpy op, verifying kill + clean respawn on new PID
        timed_out = False
        try:
            w.call('analyze', 'np.linalg.svd(np.ones((1500, 1500)))', timeout=0.05)
        except TimeoutError:
            timed_out = True
        assert timed_out and w.p is None, 'LabWorker failed to enforce TimeoutError and kill worker'
        loaded2 = w.call('load', {'frames': frames, 'views': [], 'items': {}}, timeout=10.0)
        assert loaded2 == 12 and w.p is not None and w.p.pid != pid1, 'LabWorker failed to respawn cleanly on new PID'
        ok2, _, _ = w.call('replay', 'def control(s):\n    return "tap Space"\n', timeout=10.0)
        assert ok2, 'worker failed to replay after timeout recovery'
    finally:
        w.stop()

    # 5. Safe controller swap + Lab ownership protection + SCORE:? adaptive cooldown (Review Focus #1, #2, #3)
    a = QwenAgent()
    a.last_elapsed = 30.0
    a.ctl_vnow = ctl_view(f0)
    a.ctl_samples.append((29.8, a.ctl_vnow))
    a.ctl_samples.append((30.0, ctl_view(f1)))
    a.notes = 'SCREEN: Active arena\nPLAN: dodge'
    a.journal.append((29.0, {'MODE': 'live'}))
    good_code = 'def control(s):\n    return "hold d"\n'
    bad_code = 'def control(s):\n    return 1 / 0\n'
    _lab_install(a, (good_code, {'player': parsed_boxes['player']}, snap0), 30.0)
    assert a.ctl is not None and a.ctl.on and a.ctl_owner == 'lab', 'Lab failed to install valid controller'
    assert a.lab_installed_t == 30.0 and a.lab_looks_t == 30.0 and a.lab_next_ok == 45.0

    # Stale Coach reply (t_req=25.0 < lab_installed_t=30.0) MUST NOT overwrite Lab controller or Looks box
    prev_ctl = a.ctl
    prot_before = OURS_STATS['lab_ctl_protected']
    looks_prot_before = OURS_STATS['lab_looks_protected']
    a.last_elapsed = 32.0
    a._read_advice('SCREEN: Active arena\nOBJECTS: player 10 10 50 50\nCODE: none', 25.0, allow_actions=True)
    assert a.ctl is prev_ctl and a.ctl.on, 'Stale Coach CODE: none killed Lab controller!'
    assert OURS_STATS['lab_ctl_protected'] == prot_before + 1
    assert OURS_STATS['lab_looks_protected'] == looks_prot_before + 1

    # Friendly CODE: keep during protection window is allowed and refreshes renewed without incrementing blocked counter
    a.last_elapsed = 35.0
    a._read_advice('SCREEN: Active arena\nCODE: keep', 33.0, allow_actions=True)
    assert a.ctl is prev_ctl and a.ctl_owner == 'lab' and a.ctl.renewed == 35.0
    assert OURS_STATS['lab_ctl_protected'] == prot_before + 1

    # After protection window expires, clear ctl_samples so ONLY OURS_SAFE_CTL_SWAP live trial protects active ctl
    a.last_elapsed = 50.0
    a.ctl_samples.clear()
    swap_blk_before = OURS_STATS['ctl_swap_blocked']
    a._ctl_advice('CODE:\n```python\n' + bad_code + '\n```', owner='coach')
    assert a.ctl is prev_ctl and a.ctl.on, 'OURS_SAFE_CTL_SWAP failed to protect active controller!'
    assert OURS_STATS['ctl_swap_blocked'] == swap_blk_before + 1

    # SCORE:? adaptive cooldown prevents back-to-back Lab rounds at el=36s (< lab_next_ok=45s)
    for i in range(LAB_MIN_FRAMES):
        a.lab_rec.append((20.0 + 0.2 * i, v0, 'hold d'))
    a.lab_t = 30.0
    a.lab_rise = 0.0
    assert not _lab_due(a, 36.0), 'Lab fired during post-install cooldown!'
    assert _lab_due(a, 46.0), 'Lab failed to arm after cooldown elapsed!'

    # 6. Turn-Race guard + source wiring (Review Focus #4)
    a = QwenAgent()
    def _tr(command='click 500 500', changed=True, received=True, box=None, live=False, actor='click 500 500', after=True):
        a.last_elapsed, a.plan_t = 5.0, 1.0
        a.plan_size = (960, 540)
        a.plan_box = a.box = box
        a.plan_view = _np.zeros((54, 96), dtype=_np.float32)
        a.prev_small = a.plan_view.copy()
        if changed:
            mid = 48 if box is None else 30
            a.prev_small[25:30, mid - 2:mid + 3] = 0.65
        else:
            a.prev_small[:3, :8] = 0.65
        a.log.clear()
        a.log.append(dict(t=2.0 if after else 0.5, source='act', ops=parse_program(actor),
                          change=0.003 if received else None))
        a._read_advice('MODE: ' + ('live' if live else 'turns') + '\nACT: ' + command, 1.0)
        return a.turn_ops
    assert _tr() is None and a.turn_hold and a.turn_until == 5.0, 'Turn-Race failed to block duplicate toggle click'
    assert _tr(box=(100, 0, 500, 540)) is None
    assert _tr('click 510 500') is None
    assert _tr('click 610 500') and _tr(changed=False) and _tr(received=False)
    assert _tr('dblclick 500 500') and _tr('rclick 500 500') and _tr(after=False)
    assert _tr(actor='tap Enter') and _tr('click 500 500; click 600 500')
    assert _tr(live=True) is None and not a.turn_hold

    # Verify _send actually tags 'source'
    a.mode = 'act'
    a.table = ToolTable(_gga_tools(640, 360))
    a._send(parse_program('click 500 500'), 640, 360, 2.0, 'k1')
    assert a.next_entry.get('source') == 'act', f'missing source tag in _send: {a.next_entry}'

    # Verify clean reset_game (Review Focus #3)
    a.reset_game()
    assert a.plan_view is None and a.plan_box is None and a.plan_size is None
    assert a.lab_installed_t < 0 and a.lab_looks_t < 0 and a.lab_next_ok == 0.0 and a.lab_empty_streak == 0
    assert a.ctl_owner == 'coach' and LAB.worker.p is None

    # 7. Conservative Menu & Frozen A-B-A-B loop detection
    a = QwenAgent()
    a.frozen = 4
    for i, cmd in enumerate(('tap ArrowLeft', 'tap ArrowRight', 'tap ArrowLeft', 'tap ArrowRight')):
        a.log.append({'t': float(i), 'cmd': cmd, 'change': 0.0, 'active': 0.0, 'key': 'same_screen', 'ops': None})
    assert a._looping(), 'Frozen A-B-A-B loop not detected'
    a.log[-1]['active'] = 0.05
    assert not a._looping(), 'Moving screen falsely flagged as frozen A-B-A-B loop'

    a.log.clear()
    for i in range(3):
        a.log.append({'t': float(i), 'cmd': 'click 500 500', 'change': 0.0, 'active': 0.0, 'key': 'menu_k', 'ops': None})
    alt = menu_alternative('menu_k', 'click 500 500', a.log, 4, True)
    assert alt == 'tap Enter', f'unexpected menu_alternative: {alt}'

    # 8. Dispatch routing (sample vs unknown hidden game) + v6.1 pending-press & turn-scene guards
    a = QwenAgent()
    a.ctl = Controller(lambda s: 'hold a', 'def control(s):\n    return "hold a"', 10.0)
    a.ctl.last, a.ctl.last_t = 'hold d 300; tap Space', 10.0
    a.last_tool = 'sequence'
    a.run_entry = {'t': 10.0, 'commit': 0.5}
    a.commit_until = 10.5
    obs_seq = _Obs(
        image=b'', elapsed_s=10.2, frame=204, program_left_s=0.3,
        held={'keys': ['d'], 'buttons': [], 'pointer': None},
        program=[
            {'keys': ['d'], 'buttons': [], 'x': None, 'y': None, 'start_frame': 200, 'end_frame': 206},
            {'keys': ['Space'], 'buttons': [], 'x': None, 'y': None, 'start_frame': 206, 'end_frame': 208},
        ],
        info={'fps': 20},
    )
    assert a._pending_press(obs_seq, 10.2), '_pending_press failed to protect scheduled Space press'
    obs_hold_only = _Obs(
        image=b'', elapsed_s=10.2, frame=204, program_left_s=0.3,
        held={'keys': ['d'], 'buttons': [], 'pointer': None},
        program=[
            {'keys': ['d'], 'buttons': [], 'x': None, 'y': None, 'start_frame': 200, 'end_frame': 210},
            {'keys': [], 'buttons': [], 'x': None, 'y': None, 'start_frame': 210, 'end_frame': 210},
        ],
        info={'fps': 20},
    )
    assert not a._pending_press(obs_hold_only, 10.2), '_pending_press falsely blocked plain release/hold'

    if USE_SOLVERS:
        from solvers.dispatch import game_of
        buf = _io.BytesIO()
        f0.save(buf, format='JPEG')
        obs_sample = _Obs(image=buf.getvalue(), elapsed_s=0.2,
                          info={'description': 'Fly home through a lawless solar system', 'width': 320, 'height': 180})
        obs_hidden = _Obs(image=buf.getvalue(), elapsed_s=0.2,
                          info={'description': 'Totally unseen hidden competition game', 'width': 320, 'height': 180})
        assert game_of(obs_sample) == 'asteroid_capitalist', f'bad sample routing: {game_of(obs_sample)}'
        assert game_of(obs_hidden) is None, f'hidden game misrouted: {game_of(obs_hidden)}'

    # 9. [v6.2] Unlabelled controller recovery + Lab ownership interaction (OURS_CTL_UNLABELLED)
    a = QwenAgent()
    a.last_elapsed = 12.0
    a.ctl_vnow = ctl_view(f0)
    a.ctl_samples.append((11.8, a.ctl_vnow))
    a.ctl_samples.append((12.0, ctl_view(f1)))
    rescued_before = OURS_STATS['ctl_unlabelled_rescued']
    a._ctl_advice("SCREEN: Arena\nMODE: live\n```python\ndef control(s):\n    return 'hold d'\n```")
    assert a.ctl is not None and a.ctl.on and OURS_STATS['ctl_unlabelled_rescued'] == rescued_before + 1
    assert ctl_reply_payload("MODE: turns\n```python\ndef control(s):\n    return 'hold d'\n```")[0] is None
    # Protected Lab controller MUST NOT be overwritten by a stale unlabelled Coach controller
    a.ctl_owner = 'lab'
    a.lab_installed_t = 30.0
    a.last_elapsed = 32.0
    prev_lab_ctl = a.ctl
    prot_before2 = OURS_STATS['lab_ctl_protected']
    a._read_advice("SCREEN: Arena\nMODE: live\n```python\ndef control(s):\n    return 'hold a'\n```", 25.0, allow_actions=True)
    assert a.ctl is prev_lab_ctl and OURS_STATS['lab_ctl_protected'] == prot_before2 + 1

    # 10. [v6.2] Controller resume_t watchdog + MeleePulse (OURS_CTL_RESUME_T / OURS_MELEE_PULSE)
    a = QwenAgent()
    a.ctl = Controller(lambda s: '', "def control(s):\n    return ''", 5.0)
    a.ctl.last, a.ctl.last_t = 'hold d', 5.0
    a.ctl.on, a.ctl.stopped, a.ctl.stop_t = False, 'scene change', 6.0
    a.last_elapsed = 30.0
    a._ctl_advice('CODE: keep')
    assert a.ctl.on and a.ctl.resume_t == 30.0
    assert a._ctl_step(f0, 32.0, 0.01, '', 320, 180, 'k0') is not None and a.ctl.on
    a.last_elapsed = 40.0
    a._ctl_advice('CODE: keep')
    assert a.ctl.resume_t == 30.0

    assert melee_buttons({'description': 'Fight melee foes in arena', 'controls': 'AD move, quick attack with J, heavy smash K'}) == ('j', 'k')
    assert melee_buttons({'description': 'Fight foes using stamina', 'controls': 'attack with J'}) == ()
    mp = MeleePulse(('j',))
    act_m = mp.apply(Action('sequence', {'steps': [{'keys': ['d', 'j'], 'buttons': [], 'duration_ms': 400}, {'keys': [], 'buttons': [], 'duration_ms': 0}]}), 10.0, False, True)
    assert act_m.tool == 'sequence' and len(act_m.params['steps']) == 3 and act_m.params['steps'][1]['keys'] == ['d']

    # 11. [v6.2] Read-only np/cv2/s.arr in BOTH live ctl_compile AND lab_worker.py replay (OURS_CTL_NP_CV2)
    np_src = "import numpy as np\ndef control(s):\n    m = float(np.mean(s.arr))\n    return 'hold d' if m >= 0 else 'hold a'\n"
    fn_np, err_np = ctl_compile(np_src)
    assert fn_np is not None and not err_np, f'np controller compile failed: {err_np}'
    c_np = Controller(fn_np, np_src, 1.0)
    t_np, e_np = c_np.call(ctl_view(f0), None, 1.0, tr)
    assert t_np == 'hold d' and not e_np, f'np controller call failed: {(t_np, e_np)}'
    # Verify I/O functions are blocked by _ReadOnlyProxy
    bad_io_fn, _ = ctl_compile("def control(s):\n    np.save('/tmp/x.npy', s.arr)\n    return 'hold d'\n")
    assert bad_io_fn is not None
    _, io_err = Controller(bad_io_fn, '', 1.0).call(ctl_view(f0), None, 1.0, tr)
    assert io_err and 'not allowed' in io_err, f'np.save was NOT blocked: {io_err!r}'
    # Verify lab_worker.py replay also supports np + s.arr identically
    w2 = LabWorker()
    try:
        assert w2.call('load', {'frames': frames, 'views': [], 'items': {}}, timeout=10.0) == 12
        ok_np, msg_np, _ = w2.call('replay', np_src, timeout=10.0)
        assert ok_np, f'lab_worker np/s.arr replay failed: {msg_np}'
    finally:
        w2.stop()

    print('ALL 11 v6.2 OFFLINE UNIT TESTS PASSED!')


if not RERUN:
    _run_v6_unit_tests()
'''


HEADER_MD = """# GGA v6.2: Hybrid B20+ Generalist Agent (`v6.1 + Unlabelled CTL + Resume-T + MeleePulse + Read-Only np/cv2/s.arr Sandbox`)

Built from the verified Apache-2.0 upstream stack (`goodpjw2008` B20, `ozertuu` v21 / `huikang` sample solvers, `kindasomethin` Turn Mode v2, `kalidenaiarys` Turn-Race guard, `dennis6886` conservative menu/loop recovery, `flexonafft` safe controller swap & pending-press protection, `evgendvorkin` unlabelled controller recovery & `resume_t` watchdog fix, `lightningv08` melee pulse, `dfranzen` + `nihilisticneuralnet` Qwen3.8-Flash-Next SGLang serving).

### Key `v6.2` Refinements (directly on top of `v6.1` = `0.410` Public LB)
- **Preserves `v6.1` winning backbone 100%**: Keeps hardened `LabWorker` (`MAXREQ=4`, `MAMBA_CACHE=32`, adaptive cooldown `15s/20s/30s`, `LAB_PROTECT_S=12s`, exception-only rollback), `Looks`, `OURS_CTL_PENDING_PRESS`, `OURS_TURN_SCENE_GUARD`, and `TURN_SETTLE_MAX_S=2.5`.
- **`OURS_CTL_UNLABELLED = True`**: Recovers single unambiguous `def control(s):` when Coach omits `CODE:` in live mode while respecting `LAB_PROTECT_S` and `OURS_SAFE_CTL_SWAP`.
- **`OURS_CTL_RESUME_T = True`**: Anchors quiet-watchdog to actual `resume_t` on resume transitions (`CODE: keep` and `OURS_CTL_RESUME` hit-flash recovery) without extending on active renewal.
- **`OURS_MELEE_PULSE = True`**: Releases held melee attack key/LMB after 100 ms while preserving directional movement on edge-triggered fighter games (excluding ammo/stamina/charge games).
- **`OURS_CTL_NP_CV2 = True`**: Exposes read-only `np`, `cv2`, `s.arr`, and `s.prev_arr` identically in both live `ctl_compile` and `lab_worker.py` replay sandbox (blocking file/GUI I/O), and informs `SYSTEM_LAB` without bloating Coach prompts.
"""


def build() -> None:
    assert B20_PATH.is_file(), f"Missing pinned base notebook: {B20_PATH}"
    nb_in = json.loads(B20_PATH.read_text())
    cells_in = nb_in["cells"]
    assert len(cells_in) == 38, f"Unexpected B20 cell count: {len(cells_in)}"

    out_cells = [_md(HEADER_MD)]

    # Keep cells 7..37 from B20 (Config -> SGLang -> Backends -> Agent -> lab_worker -> Lab -> o1 -> StartStep -> Solvers -> Dispatch -> Submit)
    for idx in range(7, 38):
        cell = cells_in[idx]
        s = _src(cell)
        if idx == 8:
            cell = _set_src(cell, _patch_config(s))
        elif idx == 15:
            cell = _set_src(cell, _patch_agent(s))
        elif idx == 16:
            cell = _set_src(cell, _patch_ctl_sandbox(s, is_worker=True))
        elif idx == 17:
            cell = _set_src(cell, _patch_lab(s))
        elif idx == 35:
            cell = _set_src(cell, _patch_dispatch(s))
        elif idx == 36:
            # Insert offline unit-test section right before "## 6. Submit"
            out_cells.append(_md("## 5. Offline Unit Tests (runs on commit, skipped on rerun)"))
            out_cells.append(_code(OFFLINE_TEST_CELL))
        elif idx == 37:
            cell = _set_src(cell, _patch_serve(s))
        else:
            cell = _set_src(cell, s)
        out_cells.append(cell)

    # Validate Python AST of every code cell (stripping %%writefile magic first line)
    for i, c in enumerate(out_cells):
        if c["cell_type"] != "code":
            continue
        code = _src(c)
        lines = code.splitlines()
        if lines and lines[0].startswith("%%writefile "):
            code = "\n".join(lines[1:])
        try:
            ast.parse(code)
        except SyntaxError as e:
            raise AssertionError(f"SyntaxError in output cell {i}: {e}") from e

    nb_out = {
        "cells": out_cells,
        "metadata": nb_in.get("metadata", {}),
        "nbformat": nb_in.get("nbformat", 4),
        "nbformat_minor": nb_in.get("nbformat_minor", 4),
    }
    OUT_PATH.write_text(json.dumps(nb_out, indent=1, ensure_ascii=False) + "\n")
    print(f"Built {OUT_PATH} ({len(out_cells)} cells, {OUT_PATH.stat().st_size:,} bytes) — AST OK")


if __name__ == "__main__":
    build()
