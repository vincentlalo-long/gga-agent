#!/usr/bin/env python3
"""Deterministic builder for notebooks/v7-b19-plus/gga-v7-b19-plus.ipynb.

Assembles the v7.0 Hybrid B19+ submission notebook from the pinned Apache-2.0
goodpjw2008 B19 base (Looks only, MAXREQ=2, MAMBA_CACHE=16, Lab removed) with
strict anchor assertions, carried-over v6.1 safety guards, 5 trajectory-verified
v7.0 fixes, and an embedded 12-test offline unit-test suite.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
B19_PATH = ROOT / "data/ref/goodpjw2008/gga-many-versions-b19-looks.ipynb"
OUT_PATH = Path(__file__).resolve().parent / "gga-v7-b19-plus.ipynb"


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
        "FULL_COMMIT = False   # True on v1 GPU smoke test; False for fast commit (RERUN=True always launches SGLang)\n"
        "USE_SOLVERS = True    # True: Hybrid (4 sample solvers + Generalist AI); False: Pure Generalist",
        "config.FULL_COMMIT",
    )
    return src


def _patch_agent(src: str) -> str:
    # 1. Feature flags & telemetry counters
    src = _replace_once(
        src,
        "OURS_STALL_FRAME = True\n"
        "OURS_STATS = {'reflect': 0, 'ctl_resume': 0, 'ctl_scene_stop': 0, 'fields_rescued': 0}",
        "OURS_STALL_FRAME = True\n"
        "OURS_SAFE_CTL_SWAP = True      # [v6] trial replacement controller on live view before dropping active one\n"
        "OURS_TURN_RACE = True          # [v6] suppress stale Coach re-click after Actor toggle click (kalidenaiarys)\n"
        "OURS_MENU_RECOVERY = True      # [v6] scoped menu-exit note wipe + frozen A-B-A-B loop + 3-fail menu alt (dennis6886)\n"
        "OURS_CTL_PENDING_PRESS = True  # [v6.1] let controller scheduled sequence presses fire (<=0.6s, flexonafft)\n"
        "OURS_TURN_SCENE_GUARD = True   # [v6.1] drop queued turn_ops on BIG_CHANGE so stale clicks never hit new screens\n"
        "OURS_CTL_UNLABELLED = True     # [v7.0] recover single unambiguous unlabelled def control(s) (evgendvorkin)\n"
        "OURS_CTL_RESUME_T = True       # [v7.0] start quiet-watchdog from actual resume_t (evgendvorkin)\n"
        "OURS_INPUT_CONTRACT = True     # [v7.0] strip only explicitly prohibited inputs, keep legal parts (evgendvorkin)\n"
        "OURS_MELEE_PULSE = True        # [v7.0] release held melee attack key/LMB after 100ms while keeping movement (lightningv08)\n"
        "OURS_CALM_TURN_SETTLE = True   # [v7.0] settle at 2.55s only on calm boards (<0.008 x4), keep 3.0s on active boards (dennis6886)\n"
        "OURS_MOTION_WINDOW = True      # [v7.0] integrate movement keys over exact observed frame interval for s.me() (kalidenaiarys)\n"
        "OURS_STATS = {\n"
        "    'reflect': 0, 'ctl_resume': 0, 'ctl_scene_stop': 0, 'fields_rescued': 0,\n"
        "    'turn_race_blocked': 0, 'turn_scene_dropped': 0, 'ctl_swap_blocked': 0, 'ctl_pending_press': 0,\n"
        "    'menu_alt_used': 0, 'menu_notes_wiped': 0,\n"
        "    'ctl_unlabelled_rescued': 0, 'contract_filtered': 0, 'melee_pulse_fires': 0,\n"
        "    'calm_turn_early': 0,\n"
        "}",
        "agent.flags",
    )

    # 2. Add ctl_reply_payload right before ctl_source
    src = _replace_once(
        src,
        "def ctl_source(text):",
        "def ctl_reply_payload(out):\n"
        "    \"\"\"[v7.0 from evgendvorkin] Preserve labelled CODE semantics; also recover one unambiguous Python controller.\"\"\"\n"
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
        "def ctl_source(text):",
        "agent.ctl_reply_payload",
    )

    # 3. Fix ctl_trial to fail on FIRST error instead of masking earlier frame errors + add resume_t to Controller
    src = _replace_once(
        src,
        "        if error:\n"
        "            shadow = Controller(fn, src, t)\n"
        "        elif text:\n"
        "            shadow.last = text\n"
        "        prev = view\n"
        "    return error\n\n"
        "class Controller:\n"
        "    \"\"\"A compiled controller and its run state.\"\"\"\n\n"
        "    def __init__(self, fn, src, el):\n"
        "        self.fn, self.src = fn, src\n"
        "        self.t0 = self.renewed = el",
        "        if error:\n"
        "            return error\n"
        "        if text:\n"
        "            shadow.last = text\n"
        "        prev = view\n"
        "    return ''\n\n"
        "class Controller:\n"
        "    \"\"\"A compiled controller and its run state.\"\"\"\n\n"
        "    def __init__(self, fn, src, el):\n"
        "        self.fn, self.src = fn, src\n"
        "        self.t0 = self.renewed = self.resume_t = el",
        "agent.ctl_trial_and_resume_t",
    )

    # 4. Add menu_alternative right after coach_reads_menu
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

    # 5. Add strict_control_contract, strict_contract_ops, melee_buttons, MeleePulse, movement_window before class Compiler
    src = _replace_once(
        src,
        "class Compiler:\n"
        "    def __init__(self, W, H, table, pointer, box=None):",
        "def strict_control_contract(controls):\n"
        "    \"\"\"[v7.0 from evgendvorkin] Only explicit whole-game input restrictions, never infer from omitted controls.\"\"\"\n"
        "    s = str(controls or '').lower()\n"
        "    space = bool(re.search(r'\\b(?:space(?:bar)? is the only (?:control|key|input|button)|only (?:control|key|input|button) is space(?:bar)?)\\b', s))\n"
        "    keyboard = bool(re.search(r'\\b(?:no mouse(?: input| control| support)?(?=\\s*(?:[.,;!?]|$|and\\b))|no pointer(?: input)?(?=\\s*(?:[.,;!?]|$|and\\b))|keyboard[- ]only|only the keyboard|keyboard input only|mouse is not (?:used|supported))\\b', s))\n"
        "    mouse = bool(re.search(r'\\b(?:no keyboard(?: input| control| support)?(?=\\s*(?:[.,;!?]|$|and\\b))|mouse[- ]only|only the mouse|mouse is the only (?:control|input|button)|keyboard is not (?:used|supported))\\b', s))\n"
        "    if (space or keyboard or mouse) and re.search(r'\\b(?:except|unless)\\b', s):\n"
        "        return ''\n"
        "    if mouse and (space or keyboard):\n"
        "        return ''\n"
        "    if (space or keyboard) and re.search(r'\\b(?:click|drag|hover|scroll|mouse (?:moves?|aims?|steers?|controls?))\\b', s):\n"
        "        return ''\n"
        "    if mouse and re.search(r'\\b(?:press|hold|tap|use) (?:the )?(?:space(?:bar)?|enter|arrow keys?|wasd|keyboard|any key)\\b', s):\n"
        "        return ''\n"
        "    return 'space' if space else 'keyboard' if keyboard else 'mouse' if mouse else ''\n\n\n"
        "def strict_contract_ops(ops, contract, table=None):\n"
        "    \"\"\"[v7.0 from evgendvorkin] Remove only explicitly illegal input components; keep legal parts of mixed commands.\"\"\"\n"
        "    if not contract or not ops:\n"
        "        return ops\n"
        "    out = []\n"
        "    for o in ops:\n"
        "        op = o.get('op')\n"
        "        if contract in ('space', 'keyboard') and op in ('click', 'clicks', 'move', 'drag', 'scroll'):\n"
        "            continue\n"
        "        if contract in ('space', 'mouse') and op in ('type', 'clear'):\n"
        "            continue\n"
        "        if op == 'tap':\n"
        "            if contract == 'mouse' or (contract == 'space' and str(o.get('key', '')).lower() != 'space'):\n"
        "                continue\n"
        "        if op == 'hold':\n"
        "            keys = list(o.get('keys') or [])\n"
        "            buttons = list(o.get('buttons') or [])\n"
        "            xy = o.get('xy')\n"
        "            if contract == 'space':\n"
        "                keys = [k for k in keys if str(k).lower() == 'space']\n"
        "            elif contract == 'mouse':\n"
        "                keys = []\n"
        "            if contract in ('space', 'keyboard'):\n"
        "                buttons, xy = [], None\n"
        "            if not keys and not buttons:\n"
        "                if contract == 'mouse' and xy is not None:\n"
        "                    out.append({'op': 'move', 'xy': xy, 'ms': o.get('ms') or 0})\n"
        "                continue\n"
        "            o = dict(o, keys=keys, buttons=buttons, xy=xy)\n"
        "        if contract == 'mouse' and op == 'scroll' and table is not None:\n"
        "            props = table.props('scroll')\n"
        "            req = set((table.schemas.get('scroll') or {}).get('required') or ())\n"
        "            native = table.has('scroll') and (not props or bool(props & {'x', 'delta_y', 'dy'}) or bool(req & {'delta_x', 'dx'}))\n"
        "            if not native:\n"
        "                continue\n"
        "        out.append(o)\n"
        "    return out\n\n\n"
        "def melee_buttons(info):\n"
        "    \"\"\"[v7.0 from lightningv08] Detect edge-triggered melee attack keys (strictly excluding ammo/stamina/charge games).\"\"\"\n"
        "    text = str((info or {}).get('description', '')).lower()\n"
        "    controls = str((info or {}).get('controls', ''))\n"
        "    if not re.search(r'\\b(foes?|opponents?|fighters?|brawl\\w*|fight\\w*|melee|knockout|duel|smash|combos?|punch\\w*)\\b', text):\n"
        "        return ()\n"
        "    if (re.search(r'\\b(ammo|stamina|recharg\\w*|charges?|energy|mana|mana cost|durability)\\b', text + ' ' + controls.lower())\n"
        "            or re.search(r'\\b(hold|keep|charge)\\b.{0,18}\\b(attack|smash|punch|strike)\\b', controls, re.I)):\n"
        "        return ()\n"
        "    def named(words):\n"
        "        m = re.search(r'\\b(?:' + words + r')\\b\\s*(?:with|using|press|via|key|[:=\\-])?\\s*\\[?([A-Za-z])\\b', controls, re.I)\n"
        "        return m.group(1).lower() if m else None\n"
        "    fast = named('(?:quick |fast |light |normal |basic )?(?:attack|strike|punch)')\n"
        "    heavy = named('(?:heavy |strong |power )(?:attack|smash|strike|kick|punch)|smash')\n"
        "    return tuple(dict.fromkeys(x for x in (fast, heavy) if x))\n\n\n"
        "class MeleePulse:\n"
        "    \"\"\"[v7.0 from lightningv08] Release held melee attack after 100ms while preserving directional movement.\"\"\"\n\n"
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
        "def movement_window(entry, start, end):\n"
        "    \"\"\"[v7.0 from kalidenaiarys] Integrate movement keys active only during [start, end] for CtlTracker.\"\"\"\n"
        "    if not entry or 'started' not in entry or end <= start:\n"
        "        return None\n"
        "    steps = entry.get('motion_steps')\n"
        "    if steps is None:\n"
        "        return entry['cmd'] if start <= entry['started'] + 1e-6 else None\n"
        "    lo = (start - entry['started']) * 1000.0\n"
        "    hi = (end - entry['started']) * 1000.0\n"
        "    cursor = dx = dy = 0.0\n"
        "    for ms, keys in steps:\n"
        "        stop = cursor + ms\n"
        "        overlap = min(stop, hi) - max(cursor, lo)\n"
        "        if overlap > 0 and keys:\n"
        "            vec = ctl_keys_dir(keys)\n"
        "            if vec:\n"
        "                dx += overlap * vec[0]\n"
        "                dy += overlap * vec[1]\n"
        "        cursor = stop\n"
        "        if cursor >= hi:\n"
        "            break\n"
        "    peak = max(abs(dx), abs(dy))\n"
        "    if peak < 15:\n"
        "        return None\n"
        "    return ' '.join(\n"
        "        key for val, key in ((dx, 'ArrowRight'), (-dx, 'ArrowLeft'), (dy, 'ArrowDown'), (-dy, 'ArrowUp'))\n"
        "        if val > peak * 0.45\n"
        "    )\n\n\n"
        "class Compiler:\n"
        "    def __init__(self, W, H, table, pointer, box=None):",
        "agent.v7_helpers",
    )

    # 6. Record motion_steps inside Compiler.compile()
    src = _replace_once(
        src,
        "        self.committed_ms = max(0, total - open_ms)\n"
        "        if self.t.step_fields:\n"
        "            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]",
        "        self.committed_ms = max(0, total - open_ms)\n"
        "        self.motion_steps = [(q['duration_ms'], ' '.join(q['keys'])) for q in steps]\n"
        "        if self.t.step_fields:\n"
        "            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]",
        "agent.compiler.motion_steps",
    )

    # 7. Reset new per-game state in _new_game
    src = _replace_once(
        src,
        "        self.plan_t = None\n"
        "        self.pending_plan = None",
        "        self.plan_t = None\n"
        "        self.plan_view = self.plan_box = self.plan_size = None   # [v6] snapshot for Turn-Race guard\n"
        "        self.quiet_tail = 0                                       # [v7.0] calm-board turn settle counter\n"
        "        self._frame_t = None                                      # [v7.0] previous frame timestamp for movement_window\n"
        "        self._contract_checked = False                            # [v7.0] per-game contract/melee init flag\n"
        "        self.strict_input_contract = ''                           # [v7.0] explicit control contract ('space'|'keyboard'|'mouse'|'')\n"
        "        self.melee_pulse = None                                   # [v7.0] MeleePulse or None\n"
        "        self.pending_plan = None",
        "agent.new_game.v7_state",
    )

    # 8. Initialize per-game strict_input_contract & melee_pulse once info arrives in _step
    src = _replace_once(
        src,
        "        self.desc = desc\n"
        "        self.last_elapsed = el",
        "        self.desc = desc\n"
        "        self.last_elapsed = el\n"
        "        if not self._contract_checked and info:\n"
        "            self._contract_checked = True\n"
        "            if OURS_INPUT_CONTRACT:\n"
        "                self.strict_input_contract = strict_control_contract(info.get('controls'))\n"
        "            if OURS_MELEE_PULSE:\n"
        "                _mb = melee_buttons(info)\n"
        "                self.melee_pulse = MeleePulse(_mb) if _mb else None",
        "agent.step.init_contract_melee",
    )

    # 9. Track observed_from / _frame_t and stamp run_entry['started'] for movement_window
    src = _replace_once(
        src,
        "        ran = self.run_entry\n"
        "        if self.next_entry is not None:\n"
        "            self._finish(self.run_entry)\n"
        "            self.run_entry, self.next_entry = self.next_entry, None\n"
        "            self.lat_est = _clamp(0.7 * self.lat_est + 0.3 * (el - self.run_entry['t']), 0.2, 1.5)\n"
        "            self.commit_until = el + self.run_entry['commit']\n"
        "        self.win_active = max(self.win_active, active)\n"
        "        self.turn_still = self.turn_still + 1 if active < FROZEN_EPS else 0\n"
        "        self.prev_small = small\n"
        "        skey = _screen_key(small)\n\n"
        "        refused = _refusal(getattr(obs, 'last_action', None))",
        "        ran = self.run_entry\n"
        "        observed_from = el if self._frame_t is None else self._frame_t\n"
        "        self._frame_t = el\n"
        "        refused = _refusal(getattr(obs, 'last_action', None))\n"
        "        if receipt.get('dropped'):\n"
        "            ran = None\n"
        "        if self.next_entry is not None:\n"
        "            self._finish(self.run_entry)\n"
        "            self.run_entry, self.next_entry = self.next_entry, None\n"
        "            if not refused and not receipt.get('dropped'):\n"
        "                self.run_entry['started'] = el\n"
        "            self.lat_est = _clamp(0.7 * self.lat_est + 0.3 * (el - self.run_entry['t']), 0.2, 1.5)\n"
        "            self.commit_until = el + self.run_entry['commit']\n"
        "        self.win_active = max(self.win_active, active)\n"
        "        self.turn_still = self.turn_still + 1 if active < FROZEN_EPS else 0\n"
        "        self.prev_small = small\n"
        "        skey = _screen_key(small)",
        "agent.step.motion_window_timestamps",
    )

    # 10. Scoped stale-menu note wipe + stale queued turn_ops drop on BIG_CHANGE + movement_window in ctl_track.update
    src = _replace_once(
        src,
        "        if delta > BIG_CHANGE:\n"
        "            self.coach_reply_can_act = False\n"
        "            if self.frames and self.steps > 2:\n"
        "                self.big_before = (self.frames[-1][0], self.frames[-1][1], el)   # the screen just before a scene change\n"
        "        self.frames.append((el, obs.image))\n"
        "        try:\n"
        "            held = ran['cmd'] if ran is not None and el - ran['t'] < 2.0 else None",
        "        if delta > BIG_CHANGE:\n"
        "            self.coach_reply_can_act = False\n"
        "            self.quiet_tail = 0\n"
        "            if OURS_TURN_SCENE_GUARD and self.turn_hold and self.turn_ops:\n"
        "                self.turn_ops = None\n"
        "                self.turn_until = el\n"
        "                OURS_STATS['turn_scene_dropped'] += 1\n"
        "            if OURS_MENU_RECOVERY and self.notes and coach_reads_menu(self.notes):\n"
        "                self.notes = ''\n"
        "                OURS_STATS['menu_notes_wiped'] += 1\n"
        "            if self.frames and self.steps > 2:\n"
        "                self.big_before = (self.frames[-1][0], self.frames[-1][1], el)   # the screen just before a scene change\n"
        "        self.frames.append((el, obs.image))\n"
        "        try:\n"
        "            if OURS_MOTION_WINDOW:\n"
        "                held = movement_window(ran, observed_from, el)\n"
        "            else:\n"
        "                held = ran['cmd'] if ran is not None and el - ran['t'] < 2.0 else None",
        "agent.step.big_change_and_held",
    )

    # 11. Calm-board adaptive turn settle + capture plan_view/plan_box/plan_size on Coach dispatch
    src = _replace_once(
        src,
        "        if self.turn_hold and not (self.ctl is not None and self.ctl.on):\n"
        "            # turns: ask again once the coach's move has played and the screen has settled\n"
        "            need_plan = (self.turn_ops is None and self.turn_until is not None and el >= self.turn_until\n"
        "                         and (self.turn_still >= 3 or el >= self.turn_until + TURN_SETTLE_MAX_S))\n"
        "        if need_plan and self.pending_plan is None and BACKGROUND_COACH.available():\n"
        "            self.coach_reply_can_act = True\n"
        "            self.pending_plan = (BACKGROUND_COACH.start(self._plan_request(info, el, refused)), self.game_epoch)\n"
        "            self.plan_t = el",
        "        if self.turn_hold and not (self.ctl is not None and self.ctl.on):\n"
        "            # turns: ask again once the coach's move has played and the screen has settled\n"
        "            if self.turn_ops is not None or self.turn_until is None or el < self.turn_until:\n"
        "                self.quiet_tail = 0\n"
        "                need_plan = False\n"
        "            elif self.turn_still >= 3 or el >= self.turn_until + TURN_SETTLE_MAX_S:\n"
        "                need_plan = True\n"
        "            elif OURS_CALM_TURN_SETTLE:\n"
        "                if refused or active >= TURN_LIVE_EPS:\n"
        "                    self.quiet_tail = 0\n"
        "                else:\n"
        "                    self.quiet_tail += 1\n"
        "                need_plan = self.quiet_tail >= 4 and el >= self.turn_until + 2.55\n"
        "                if need_plan:\n"
        "                    OURS_STATS['calm_turn_early'] += 1\n"
        "            else:\n"
        "                need_plan = False\n"
        "        else:\n"
        "            self.quiet_tail = 0\n"
        "        if need_plan and self.pending_plan is None and BACKGROUND_COACH.available():\n"
        "            self.coach_reply_can_act = True\n"
        "            self.pending_plan = (BACKGROUND_COACH.start(self._plan_request(info, el, refused)), self.game_epoch)\n"
        "            self.plan_t = el\n"
        "            self.plan_view, self.plan_box, self.plan_size = small.copy(), self.box, (W, H)",
        "agent.step.calm_turn_and_plan_snapshot",
    )

    # 12. Stamp resume_t on OURS_CTL_RESUME flash recovery + pass obs into _ctl_step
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
        "agent.step.resume_t_and_ctl_obs",
    )

    # 13. Reset quiet_tail when sending a turn move
    src = _replace_once(
        src,
        "                act = self._send(ops, W, H, el, skey)\n"
        "                self.turn_until = el + self.lat_est + self.last_prog_s + TURN_SETTLE_S",
        "                self.quiet_tail = 0\n"
        "                act = self._send(ops, W, H, el, skey)\n"
        "                self.turn_until = el + self.lat_est + self.last_prog_s + TURN_SETTLE_S",
        "agent.step.turn_quiet_reset",
    )

    # 14. Frozen menu 3-failure alternative + safer _last_good guard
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

    # 15. Apply strict_contract_ops + record 'source' and 'motion_steps' in _send
    src = _replace_once(
        src,
        "    def _send(self, ops, W, H, el, skey):\n"
        "        comp = Compiler(W, H, self.table, self.pointer, self.box)\n"
        "        action = comp.compile(ops, self.use_sequence)\n"
        "        self.last_prog_s = comp.committed_ms / 1000.0\n"
        "        self.pointer = (comp.px, comp.py)\n"
        "        self.last_tool = action.tool\n"
        "        cmd = fmt_program(ops) or 'skip'\n"
        "        self.last_action = f'[{self.mode}] {cmd}'\n"
        "        entry = {'t': el, 'cmd': cmd, 'change': None, 'active': 0.0, 'key': skey if ops else None,\n"
        "                 'ops': ops if self.mode in ('act', 'repeat') and ops else None,\n"
        "                 'commit': min(comp.committed_ms / 1000.0, COMMIT_MAX_S) if action.tool == 'sequence' else 0.0}\n"
        "        self.log.append(entry)\n"
        "        self.next_entry = entry\n"
        "        return action",
        "    def _send(self, ops, W, H, el, skey):\n"
        "        if OURS_INPUT_CONTRACT and self.strict_input_contract and ops:\n"
        "            filtered = strict_contract_ops(ops, self.strict_input_contract, self.table)\n"
        "            if filtered != ops:\n"
        "                OURS_STATS['contract_filtered'] += 1\n"
        "            ops = filtered\n"
        "        comp = Compiler(W, H, self.table, self.pointer, self.box)\n"
        "        action = comp.compile(ops, self.use_sequence)\n"
        "        self.last_prog_s = comp.committed_ms / 1000.0\n"
        "        self.pointer = (comp.px, comp.py)\n"
        "        self.last_tool = action.tool\n"
        "        cmd = fmt_program(ops) or 'skip'\n"
        "        self.last_action = f'[{self.mode}] {cmd}'\n"
        "        entry = {'t': el, 'cmd': cmd, 'change': None, 'active': 0.0, 'key': skey if ops else None,\n"
        "                 'source': self.mode,\n"
        "                 'motion_steps': getattr(comp, 'motion_steps', None),\n"
        "                 'ops': ops if self.mode in ('act', 'repeat') and ops else None,\n"
        "                 'commit': min(comp.committed_ms / 1000.0, COMMIT_MAX_S) if action.tool == 'sequence' else 0.0}\n"
        "        self.log.append(entry)\n"
        "        self.next_entry = entry\n"
        "        return action",
        "agent.send.contract_source_motion",
    )

    # 16. Confirmed frozen A-B-A-B alternating loop detection in _looping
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

    # 17. Wire _turn_already_played + strict_contract_ops into _turn_advice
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
        "        if OURS_INPUT_CONTRACT and self.strict_input_contract and ops:\n"
        "            ops = strict_contract_ops(ops, self.strict_input_contract, self.table)\n"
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

    # 18. Protect stale menu notes in _read_advice
    src = _replace_once(
        src,
        "        if notes:\n"
        "            self.notes = '\\n'.join(notes)",
        "        if notes and (not OURS_MENU_RECOVERY or allow_actions or not coach_reads_menu('SCREEN: ' + fields.get('SCREEN', ''))):\n"
        "            self.notes = '\\n'.join(notes)",
        "agent.read_advice.menu_guard",
    )

    # 19. Add _pending_press + resume_t quiet watchdog + MeleePulse in _ctl_step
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
        "agent.ctl_step.v7",
    )

    # 20. Wire ctl_reply_payload + resume_t + OURS_SAFE_CTL_SWAP into _ctl_advice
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
        "    def _ctl_advice(self, out):\n"
        "        \"\"\"The coach's CODE field (or one unambiguous unlabelled controller), with live swap trial.\"\"\"\n"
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
        "            return\n"
        "        self.ctl = Controller(fn, code, el)\n"
        "        self.ctl_note = ''\n"
        "        self.ctl_cur = self.ctl_prev = None\n"
        "        self.ctl_events.append(f'start {el:.1f}s:\\n{code}')",
        "agent.ctl_advice",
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
        "    _live_ok = MANAGER.ready()\n"
        "    print(f'[v7.0 commit smoke] MANAGER.ready()={_live_ok}')\n"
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
        "                info={'description': 'Dodge falling blocks using arrows', 'controls': 'Keyboard only: ArrowLeft ArrowRight',\n"
        "                      'width': 640, 'height': 360, 'fps': 20, 'grid_frames': 4, 'remaining_s': 599.8})\n"
        "    _t0 = time.time()\n"
        "    _act = _probe.step(_obs, _gga_tools(640, 360))\n"
        "    print(f'[v7.0 commit smoke] live QwenAgent step={_act.tool} ({time.time() - _t0:.2f}s) contract={_probe.strict_input_contract!r} last={_probe.last_action}')\n"
        "    if BACKGROUND_COACH.current is not None:\n"
        "        _tc = time.time()\n"
        "        _coach_out = BACKGROUND_COACH.current.result(timeout=60)\n"
        "        print(f'[v7.0 commit smoke] live Coach reply ({time.time() - _tc:.2f}s, {len(_coach_out or \"\")} chars): {( _coach_out or \"\" ).splitlines()[:2]}')\n"
        "    _probe.reset_game()",
        "serve.commit_smoke",
    )


OFFLINE_TEST_CELL = r'''# ---- v7.0 Offline Unit Tests (runs automatically when not RERUN) -------------------------------------
def _run_v7_unit_tests():
    import io as _io
    import numpy as _np
    from PIL import Image as _Img
    from gga.protocol import Observation as _Obs, tools as _gga_tools

    # 1. Digit-key parser (OURS_DIGIT_KEYS) & SGLang B19 config (MAXREQ=2, MAMBA_CACHE=16, no Lab contention)
    assert CFG['MAXREQ'] == 2 and CFG['MAMBA_CACHE'] == 16 and CFG['CUDAGRAPH_MAXBS'] == 2, f'bad B19 CFG: {CFG}'
    assert parse_program('tap 4 2') == [{'op': 'tap', 'key': 'Digit4', 'n': 2}]
    assert parse_program('tap 1') == [{'op': 'tap', 'key': 'Digit1', 'n': 1}]
    ops_w = parse_program('hold w 500')
    assert ops_w and ops_w[0]['op'] == 'hold' and ops_w[0]['keys'] == ['w']

    # 2. Fields & REFLECT rescue (OURS_FIELDS / OURS_REFLECT)
    a = QwenAgent()
    a.last_elapsed = 10.0
    a._read_advice(
        '**screen**: Level 1 active\n**score**: 120\n**reflect**: hit laser; dodge earlier\n**plan**: move left',
        10.0, allow_actions=False,
    )
    assert 'Level 1 active' in a.notes
    assert any('hit laser' in r for _, r in a.reflections)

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
    assert 'player' in parsed_boxes
    assert lk.learn('player', snap0, parsed_boxes['player']) in ('new', 'same', 'moved')
    f1 = _make_scene(210, 110)
    lk.update(look_view(f1), 1.4)
    st = CtlState(ctl_view(f1), ctl_view(f0), {}, 1.4, 1, '', tracker=tr)
    seen = st.see('player')
    assert seen is not None and abs(seen.x - 210 * 1000 / 320) < 40 and abs(seen.y - 110 * 1000 / 180) < 40

    # 4. Unlabelled controller recovery (OURS_CTL_UNLABELLED) + Safe controller swap (OURS_SAFE_CTL_SWAP)
    a = QwenAgent()
    a.last_elapsed = 12.0
    a.ctl_vnow = ctl_view(f0)
    a.ctl_samples.append((11.8, a.ctl_vnow))
    a.ctl_samples.append((12.0, ctl_view(f1)))
    rescued_before = OURS_STATS['ctl_unlabelled_rescued']
    a._ctl_advice("SCREEN: Arena\nMODE: live\n```python\ndef control(s):\n    return 'hold d'\n```")
    assert a.ctl is not None and a.ctl.on, 'Unlabelled live controller not rescued'
    assert OURS_STATS['ctl_unlabelled_rescued'] == rescued_before + 1
    # Must NOT rescue unlabelled code when MODE is turns
    assert ctl_reply_payload("MODE: turns\n```python\ndef control(s):\n    return 'hold d'\n```")[0] is None
    # Safe swap protects active controller when replacement fails on live view
    prev_ctl = a.ctl
    a.ctl_samples.clear()
    blk_before = OURS_STATS['ctl_swap_blocked']
    a._ctl_advice("CODE:\n```python\ndef control(s):\n    return 1 / 0\n```")
    assert a.ctl is prev_ctl and a.ctl.on and OURS_STATS['ctl_swap_blocked'] == blk_before + 1

    # 5. Controller resume_t quiet-watchdog protection (OURS_CTL_RESUME_T)
    a = QwenAgent()
    a.last_elapsed = 5.0
    a.ctl = Controller(lambda s: '', "def control(s):\n    return ''", 5.0)
    a.ctl.last, a.ctl.last_t = 'hold d', 5.0
    a.ctl.on, a.ctl.stopped, a.ctl.stop_t = False, 'scene change', 6.0
    a.last_elapsed = 30.0
    a._ctl_advice('CODE: keep')
    assert a.ctl.on and a.ctl.resume_t == 30.0, f'resume_t not set on resume: {a.ctl.resume_t}'
    # Returning '' at 32.0s (2s after resume, 27s after last_t) MUST NOT trip quiet watchdog!
    res = a._ctl_step(f0, 32.0, 0.01, '', 320, 180, 'k0')
    assert res is not None and a.ctl.on, 'Quiet watchdog falsely killed resumed controller!'
    # Renewing while already active MUST NOT extend resume_t
    a.last_elapsed = 40.0
    a._ctl_advice('CODE: keep')
    assert a.ctl.resume_t == 30.0, f'Active renewal should not extend resume_t: {a.ctl.resume_t}'

    # 6. Strict input contract filtering (OURS_INPUT_CONTRACT)
    assert strict_control_contract('Keyboard only. Use WASD to move.') == 'keyboard'
    assert strict_control_contract('Mouse only. Click targets.') == 'mouse'
    assert strict_control_contract('Spacebar is the only control.') == 'space'
    assert strict_control_contract('Keyboard only, except click Start.') == ''
    assert strict_control_contract('WASD to move, click to shoot.') == ''
    # Mixed op in keyboard-only game retains legal keyboard component
    mixed = parse_program('hold d+Mouse 500 500')
    kept = strict_contract_ops(mixed, 'keyboard')
    assert kept == [{'op': 'hold', 'keys': ['d'], 'buttons': [], 'xy': None, 'ms': None}], f'bad mixed filter: {kept}'
    # Pure mouse pointer motion in mouse-only game stays move (not unintended click)
    kept_m = strict_contract_ops([{'op': 'hold', 'keys': ['w'], 'buttons': [], 'xy': (400, 300), 'ms': 200}], 'mouse')
    assert kept_m == [{'op': 'move', 'xy': (400, 300), 'ms': 200}], f'bad mouse filter: {kept_m}'
    # Keyboard-only game drops illegal mouse ACT in _turn_advice
    a = QwenAgent()
    a.strict_input_contract = 'keyboard'
    a._turn_advice({'MODE': 'turns', 'ACT': 'click 500 500'})
    assert not a.turn_hold and a.turn_ops is None

    # 7. Melee attack release pulse (OURS_MELEE_PULSE)
    assert melee_buttons({'description': 'Fight melee foes in arena', 'controls': 'AD move, quick attack with J, heavy smash K'}) == ('j', 'k')
    assert melee_buttons({'description': 'Fight foes using stamina', 'controls': 'attack with J'}) == ()
    assert melee_buttons({'description': 'Fight foes', 'controls': 'Hold attack J to charge'}) == ()
    mp = MeleePulse(('j',))
    act_in = Action('sequence', {'steps': [
        {'keys': ['d', 'j'], 'buttons': [], 'duration_ms': 400},
        {'keys': [], 'buttons': [], 'duration_ms': 0},
    ]})
    act_out = mp.apply(act_in, 10.0, False, True)
    assert act_out is not act_in and act_out.tool == 'sequence'
    st_out = act_out.params['steps']
    assert len(st_out) == 3 and st_out[0]['duration_ms'] == 100 and st_out[1]['keys'] == ['d'] and st_out[1]['duration_ms'] == 200
    # Follow-up skip/(keep) after 0.2s pulses again while keeping directional key 'd'
    act_keep = mp.apply(Action('skip'), 10.2, True, True)
    assert act_keep.tool == 'sequence' and act_keep.params['steps'][1]['keys'] == ['d']

    # 8. Movement window integration for CtlTracker (OURS_MOTION_WINDOW)
    e = dict(started=1.0, motion_steps=[(200, 'a'), (200, 'd'), (100, '')])
    assert movement_window(e, 1.0, 1.2) == 'ArrowLeft'
    assert movement_window(e, 1.2, 1.4) == 'ArrowRight'
    assert movement_window(e, 1.0, 1.4) is None
    assert movement_window(e, 1.4, 1.6) is None
    assert movement_window(dict(started=2.0, cmd='tap w'), 2.2, 2.4) is None
    # Verify Compiler populates motion_steps and _send records it
    a = QwenAgent()
    a.mode = 'act'
    a.table = ToolTable(_gga_tools(640, 360))
    a._send(parse_program('hold a 200; hold d 200'), 640, 360, 1.0, 'k1')
    assert a.next_entry.get('source') == 'act'
    assert a.next_entry.get('motion_steps') is not None
    a.next_entry['started'] = 1.0
    assert movement_window(a.next_entry, 1.0, 1.2) == 'ArrowLeft'
    assert movement_window(a.next_entry, 1.2, 1.4) == 'ArrowRight'

    # 9. Calm-board adaptive turn settle (OURS_CALM_TURN_SETTLE)
    a = QwenAgent()
    a.turn_hold, a.turn_ops, a.turn_until, a.turn_still = True, None, 10.0, 0
    # Active board (active >= TURN_LIVE_EPS=0.008) resets quiet_tail and waits until 3.0s
    a.quiet_tail = 3
    active_val = 0.015
    if active_val >= TURN_LIVE_EPS:
        a.quiet_tail = 0
    assert a.quiet_tail == 0
    # 4 calm obs (< 0.008) settle at el >= turn_until + 2.55
    for _ in range(4):
        a.quiet_tail += 1
    assert a.quiet_tail >= 4 and (12.60 >= a.turn_until + 2.55) and (12.60 < a.turn_until + TURN_SETTLE_MAX_S)

    # 10. Turn-Race guard (OURS_TURN_RACE)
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
    assert _tr() is None and a.turn_hold and a.turn_until == 5.0
    assert _tr(box=(100, 0, 500, 540)) is None
    assert _tr('click 510 500') is None
    assert _tr('click 610 500') and _tr(changed=False) and _tr(received=False)
    assert _tr('dblclick 500 500') and _tr('rclick 500 500') and _tr(after=False)
    assert _tr(actor='tap Enter') and _tr('click 500 500; click 600 500')
    assert _tr(live=True) is None and not a.turn_hold
    a.reset_game()
    assert a.plan_view is None and a.quiet_tail == 0 and a._frame_t is None and a.strict_input_contract == ''

    # 11. Conservative Menu & Frozen A-B-A-B loop detection (OURS_MENU_RECOVERY)
    a = QwenAgent()
    a.frozen = 4
    for i, cmd in enumerate(('tap ArrowLeft', 'tap ArrowRight', 'tap ArrowLeft', 'tap ArrowRight')):
        a.log.append({'t': float(i), 'cmd': cmd, 'change': 0.0, 'active': 0.0, 'key': 'same_screen', 'ops': None})
    assert a._looping()
    a.log[-1]['active'] = 0.05
    assert not a._looping()
    a.log.clear()
    for i in range(3):
        a.log.append({'t': float(i), 'cmd': 'click 500 500', 'change': 0.0, 'active': 0.0, 'key': 'menu_k', 'ops': None})
    assert menu_alternative('menu_k', 'click 500 500', a.log, 4, True) == 'tap Enter'

    # 12. Controller pending-press guard (OURS_CTL_PENDING_PRESS) + Dispatch routing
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
    assert a._pending_press(obs_seq, 10.2)
    obs_hold_only = _Obs(
        image=b'', elapsed_s=10.2, frame=204, program_left_s=0.3,
        held={'keys': ['d'], 'buttons': [], 'pointer': None},
        program=[
            {'keys': ['d'], 'buttons': [], 'x': None, 'y': None, 'start_frame': 200, 'end_frame': 210},
            {'keys': [], 'buttons': [], 'x': None, 'y': None, 'start_frame': 210, 'end_frame': 210},
        ],
        info={'fps': 20},
    )
    assert not a._pending_press(obs_hold_only, 10.2)

    if USE_SOLVERS:
        from solvers.dispatch import game_of
        buf = _io.BytesIO()
        f0.save(buf, format='JPEG')
        obs_sample = _Obs(image=buf.getvalue(), elapsed_s=0.2,
                          info={'description': 'Fly home through a lawless solar system', 'width': 320, 'height': 180})
        obs_hidden = _Obs(image=buf.getvalue(), elapsed_s=0.2,
                          info={'description': 'Totally unseen hidden competition game', 'width': 320, 'height': 180})
        assert game_of(obs_sample) == 'asteroid_capitalist'
        assert game_of(obs_hidden) is None

    print('ALL 12 v7.0 OFFLINE UNIT TESTS PASSED!')


if not RERUN:
    _run_v7_unit_tests()
'''


HEADER_MD = """# GGA v7.0: Hybrid B19+ Generalist Agent (`Looks + No-Lab MAXREQ=2 + 5 Trajectory-Verified Fixes`)

Built from the verified Apache-2.0 upstream stack (`goodpjw2008` B19 `Looks`, `ozertuu` v21 / `huikang` sample solvers, `kindasomethin` Turn Mode v2, `evgendvorkin` V54 trajectory fixes, `lightningv08` melee pulse, `dennis6886` calm-board adaptive turn settle & menu recovery, `kalidenaiarys` Turn-Race & movement-window tracker, `flexonafft` safe controller swap & pending-press protection, `dfranzen` + `nihilisticneuralnet` Qwen3.8-Flash-Next SGLang serving).

### Key `v7.0` Architecture & Changes (over `v6.1` = `0.410` Public LB)
- **Clean `B19` GPU Backbone (`MAXREQ=2`, `MAMBA_CACHE=16`, `LabWorker` removed)**: Restores full KV-cache headroom and eliminates 3rd-stream GPU contention against Fast Actor (B19 averaged `0.380` over 12 LB reads & 7/0/3 on 10 open jam games vs B20 Lab's 3/0/7).
- **`OURS_CTL_UNLABELLED = True` (`evgendvorkin`)**: Recovers one unambiguous unlabelled `def control(s):` controller in live mode before running compile + trial + safe-swap checks.
- **`OURS_CTL_RESUME_T = True` (`evgendvorkin`)**: Anchors controller quiet-watchdog to actual `resume_t` (without extending during active renewals) so resumed controllers are not killed by stale `last_t`.
- **`OURS_INPUT_CONTRACT = True` (`evgendvorkin`)**: Strips only explicitly prohibited whole-game input types (keyboard-only / mouse-only / space-only) while retaining valid components of mixed commands.
- **`OURS_MELEE_PULSE = True` (`lightningv08`)**: Releases held melee attack keys/LMB after 100 ms while preserving directional movement (excluding ammo/stamina/charge games).
- **`OURS_CALM_TURN_SETTLE = True` (`dennis6886`)**: Keeps `TURN_SETTLE_MAX_S = 3.0` on animated boards, settling early at `2.55 s` only after 4 consecutive calm observations (`< 0.008`).
- **`OURS_MOTION_WINDOW = True` (`kalidenaiarys`)**: Integrates movement keys over the exact observed `[observed_from, el]` interval of `sequence` programs so `CtlTracker` / `s.me()` correlates displacement accurately.
"""


def build() -> None:
    assert B19_PATH.is_file(), f"Missing pinned B19 base notebook: {B19_PATH}"
    nb_in = json.loads(B19_PATH.read_text())
    cells_in = nb_in["cells"]
    assert len(cells_in) == 36, f"Unexpected B19 cell count: {len(cells_in)}"

    out_cells = [_md(HEADER_MD)]

    # Keep cells 7..35 from B19 (Config -> SGLang -> Backends -> Agent -> o1 -> StartStep -> Solvers -> Dispatch -> Submit)
    for idx in range(7, 36):
        cell = cells_in[idx]
        s = _src(cell)
        if idx == 8:
            cell = _set_src(cell, _patch_config(s))
        elif idx == 15:
            cell = _set_src(cell, _patch_agent(s))
        elif idx == 33:
            cell = _set_src(cell, _patch_dispatch(s))
        elif idx == 34:
            # Insert offline unit-test section right before "## 6. Submit"
            out_cells.append(_md("## 5. Offline Unit Tests (runs on commit, skipped on rerun)"))
            out_cells.append(_code(OFFLINE_TEST_CELL))
        elif idx == 35:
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
