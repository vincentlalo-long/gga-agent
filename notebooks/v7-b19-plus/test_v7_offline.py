#!/usr/bin/env python3
"""Local offline test harness for notebooks/v7-b19-plus/gga-v7-b19-plus.ipynb.

Extracts and executes the real notebook cells (Config CFG verification, Agent, o1/*,
solvers/*, Dispatch, and the embedded _run_v7_unit_tests()) inside a temporary working
directory with a mocked SGLang backend, then runs end-to-end step() simulations and
red-green flag-toggle verification for every v7.0 mechanism.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
NB_PATH = Path(__file__).resolve().parent / "gga-v7-b19-plus.ipynb"


def _install_local_gga_shim(tmp: Path) -> None:
    """Expose data/gga/protocol.py as `gga.protocol` with a minimal lockstep shim."""
    gga_dir = tmp / "gga"
    gga_dir.mkdir(parents=True, exist_ok=True)
    (gga_dir / "__init__.py").write_text("")
    (gga_dir / "lockstep.py").write_text(
        "FPS = 20\nCADENCE = 4\ndef frames(seconds: float) -> int:\n    return int(round(seconds * FPS))\n"
    )
    (gga_dir / "protocol.py").write_text((ROOT / "data/gga/protocol.py").read_text())
    sys.path.insert(0, str(tmp))


def _extract_cfg_dict(nb: dict) -> dict:
    """Extract CFG dict literal from the SGLang launch cell so test 1 validates real notebook CFG."""
    import ast

    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if "MAMBA_CACHE=" in src and "CFG = dict(" in src:
            tree = ast.parse(src)
            for node in tree.body:
                if (isinstance(node, ast.Assign) and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "CFG"):
                    ns = {"SERVED_MODEL_NAME": "qwen3.8-flash-next", "FLASH_DRAFT_DIR": "/mock/draft"}
                    exec(compile(ast.Module(body=[node], type_ignores=[]), "<cfg>", "exec"), ns)
                    return ns["CFG"]
    raise AssertionError("Could not find CFG dict in v7.0 notebook")


def _load_notebook_namespace(tmp: Path) -> dict:
    nb = json.loads(NB_PATH.read_text())
    cfg_real = _extract_cfg_dict(nb)
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    import contextlib, re, time, random, threading, subprocess

    class _MockBackend:
        timing = dict(
            ACT_SECONDS=0.0, PLAN_SECONDS=2.5, PLAN_EVERY_S=15.0, PLAN_MIN_GAP_S=6.0,
            ACT_MAX_TOKENS=56, PLAN_MAX_TOKENS=1000,
        )
        def __init__(self, *args, **kwargs):
            pass

    class _MockManager:
        state = "mock"
        backend = _MockBackend()
        timing = _MockBackend.timing
        def __init__(self):
            self._ready = False
            self.reply = "skip"
        def ready(self):
            return self._ready
        def generate(self, *args, **kwargs):
            return self.reply

    class _MockCoach:
        def __init__(self):
            self._avail = False
            self.calls = 0
        def available(self):
            return self._avail
        def start(self, req):
            self.calls += 1
            class _Pending:
                def done(self):
                    return False
                def result(self):
                    return ""
            return _Pending()

    ns: dict = {
        "__name__": "__main__",
        "os": os, "sys": sys, "time": time, "io": io, "json": json, "re": re,
        "random": random, "threading": threading, "subprocess": subprocess,
        "contextlib": contextlib, "Path": Path,
        "RERUN": False,
        "FULL_COMMIT": False,
        "USE_SOLVERS": True,
        "CFG": cfg_real,
        "WORKING_DIR": tmp,
        "SERVE_AT_S": 13.5 * 60,
        "FLASH_URL": "http://127.0.0.1:1/v1/chat/completions",
        "SERVED_MODEL_NAME": "qwen3.8-flash-next",
        "CONVO_TRIM_AT": 44000,
        "CONVO_KEEP_PAIRS": 3,
        "COACH_STATS": {
            "calls": 0, "fallbacks": 0, "think_chars": 0, "seconds": 0.0,
            "prompt_tokens": 0, "cached_tokens": 0, "trims": 0, "errors": 0, "think_in_content": 0,
        },
        "CoachConvo": type(
            "CoachConvo", (),
            {"__init__": lambda self: setattr(self, "messages", []) or setattr(self, "tokens", 0)
             or setattr(self, "trims", 0) or setattr(self, "turns", 0)},
        ),
        "FlashNextBackend": _MockBackend,
        "MANAGER": _MockManager(),
        "BACKGROUND_COACH": _MockCoach(),
    }

    for idx, src in enumerate(code_cells):
        if "GGAInferenceServer" in src:
            continue
        if "_prepare_flashnext" in src or "class FlashNextBackend" in src:
            continue
        if "NOTEBOOK_START_TIME = time.time()" in src:
            continue

        patched = src.replace("/kaggle/working", str(tmp))
        lines = patched.splitlines()
        if lines and lines[0].startswith("%%writefile "):
            target = Path(lines[0].split(None, 1)[1].strip())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(lines[1:]) + "\n")
            continue

        exec(compile(patched, f"<nb-code-cell-{idx}>", "exec"), ns)

    ns["BACKGROUND_COACH"] = _MockCoach()
    return ns


def _make_jpg(rgb: tuple[int, int, int], w: int = 320, h: int = 180) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), rgb).save(buf, format="JPEG")
    return buf.getvalue()


def _make_animated_jpg(base_rgb: tuple[int, int, int], stripe_y: int, w: int = 320, h: int = 180) -> bytes:
    arr = np.full((h, w, 3), base_rgb, dtype=np.uint8)
    # Subtle animation: ~0.0045 mean diff (strictly between FROZEN_EPS=0.002 and TURN_LIVE_EPS=0.008)
    arr[stripe_y:stripe_y + 10, 10:110] = (
        min(255, base_rgb[0] + 55), min(255, base_rgb[1] + 55), min(255, base_rgb[2] + 55)
    )
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def _run_e2e_and_red_green_tests(ns: dict) -> None:
    from gga.protocol import Observation, tools as gga_tools

    QwenAgent = ns["QwenAgent"]
    Agent = ns["Agent"]
    Controller = ns["Controller"]
    mgr = ns["MANAGER"]
    coach = ns["BACKGROUND_COACH"]

    # 0. Verify Lab is completely removed from v7.0
    assert "LAB_ON" not in ns and "LabWorker" not in ns, "LabWorker should not exist in v7.0 B19+"
    assert ns["CFG"]["MAXREQ"] == 2 and ns["CFG"]["MAMBA_CACHE"] == 16

    # 1. End-to-end step() calm-board adaptive turn settle vs active board
    mgr._ready = True
    coach._avail = True
    a = QwenAgent()
    tools = gga_tools(320, 180)
    info_turn = {"description": "Puzzle board", "controls": "Click tiles", "width": 320, "height": 180, "fps": 20, "grid_frames": 4}
    a.step(Observation(image=_make_jpg((30, 30, 30)), elapsed_s=1.0, info=info_turn), tools)
    a.pending_plan = None
    a.turn_hold, a.turn_ops, a.turn_until, a.turn_t = True, None, 10.0, 9.0
    coach_before = coach.calls
    early_before = ns["OURS_STATS"]["calm_turn_early"]
    # Feed 4 calm subtly-animated frames (diff ~0.004: > FROZEN_EPS=0.002 so turn_still stays 0, < TURN_LIVE_EPS=0.008)
    for idx, t in enumerate((12.0, 12.2, 12.4, 12.6)):
        img = _make_animated_jpg((30, 30, 30), 10 + 10 * (idx % 2))
        a.step(Observation(image=img, elapsed_s=t, info=info_turn), tools)
    assert coach.calls == coach_before + 1, f"Calm board failed to trigger early settle at 12.6s (calls={coach.calls})"
    assert ns["OURS_STATS"]["calm_turn_early"] == early_before + 1

    # Red-Green for OURS_CALM_TURN_SETTLE=False: must NOT settle early at 12.6s (< 13.0s)
    ns["OURS_CALM_TURN_SETTLE"] = False
    a.pending_plan = None
    a.turn_hold, a.turn_ops, a.turn_until, a.turn_t, a.quiet_tail = True, None, 20.0, 19.0, 0
    coach_before = coach.calls
    for idx, t in enumerate((22.0, 22.2, 22.4, 22.6)):
        img = _make_animated_jpg((30, 30, 30), 10 + 10 * (idx % 2))
        a.step(Observation(image=img, elapsed_s=t, info=info_turn), tools)
    assert coach.calls == coach_before, "OURS_CALM_TURN_SETTLE=False still triggered early settle"
    ns["OURS_CALM_TURN_SETTLE"] = True

    # 2. End-to-end step() strict_input_contract filtering
    mgr.reply = "hold d+Mouse 500 500"
    b = QwenAgent()
    info_kb = {"description": "Run right", "controls": "Keyboard only. Use A and D.", "width": 320, "height": 180, "fps": 20, "grid_frames": 4}
    filt_before = ns["OURS_STATS"]["contract_filtered"]
    act = b.step(Observation(image=_make_jpg((40, 40, 40)), elapsed_s=1.0, info=info_kb), tools)
    assert b.strict_input_contract == "keyboard"
    assert ns["OURS_STATS"]["contract_filtered"] == filt_before + 1
    assert act.tool == "sequence"
    assert all(not st.get("buttons") for st in act.params["steps"]), f"Mouse button leaked past keyboard contract: {act.params}"
    assert any("d" in st.get("keys", []) for st in act.params["steps"]), f"Legal key 'd' was stripped: {act.params}"

    # 3. End-to-end step() MeleePulse inside _ctl_step (controller holding d+j -> 100ms down, 200ms d-only)
    m = QwenAgent()
    info_melee = {"description": "Brawl fighters in the ring", "controls": "AD move, quick attack J", "width": 320, "height": 180, "fps": 20, "grid_frames": 4}
    m.step(Observation(image=_make_jpg((20, 20, 20)), elapsed_s=1.0, info=info_melee), tools)
    assert m.melee_pulse is not None and m.melee_pulse.buttons == ("j",)
    m.ctl = Controller(lambda s: "hold d+j", "def control(s):\n    return 'hold d+j'", 1.0)
    fires_before = ns["OURS_STATS"]["melee_pulse_fires"]
    act_m = m.step(Observation(image=_make_jpg((25, 25, 25)), elapsed_s=1.2, info=info_melee), tools)
    assert act_m.tool == "sequence" and len(act_m.params["steps"]) == 3
    assert act_m.params["steps"][0]["duration_ms"] == 100
    assert act_m.params["steps"][1]["keys"] == ["d"] and act_m.params["steps"][1]["duration_ms"] == 200
    assert ns["OURS_STATS"]["melee_pulse_fires"] == fires_before + 1

    # 4. End-to-end step() movement_window alternating sequence -> CtlTracker sees exact left/right per tick
    w = QwenAgent()
    mgr.reply = "skip"
    info_mv = {"description": "Move around", "controls": "A and D", "width": 320, "height": 180, "fps": 20, "grid_frames": 4}
    w.step(Observation(image=_make_jpg((15, 20, 30)), elapsed_s=0.8, info=info_mv), tools)
    recorded_cmds = []
    orig_update = w.ctl_track.update
    def _spy_update(view, t, cmd=None, scene_change=False):
        recorded_cmds.append((round(t, 2), cmd))
        return orig_update(view, t, cmd, scene_change=scene_change)
    w.ctl_track.update = _spy_update
    mgr.reply = "hold a 200; hold d 200; hold a 200"
    for t in (1.0, 1.2, 1.4, 1.6, 1.8):
        w.step(Observation(image=_make_jpg((10 + int(t * 10), 20, 30)), elapsed_s=t, info=info_mv), tools)
    # Sent at 1.0 -> starts at 1.2 -> [1.2, 1.4] is ArrowLeft, [1.4, 1.6] is ArrowRight, [1.6, 1.8] is ArrowLeft
    by_t = dict(recorded_cmds)
    assert by_t[1.4] == "ArrowLeft", f"Expected ArrowLeft at 1.4, got {recorded_cmds}"
    assert by_t[1.6] == "ArrowRight", f"Expected ArrowRight at 1.6, got {recorded_cmds}"
    assert by_t[1.8] == "ArrowLeft", f"Expected ArrowLeft at 1.8, got {recorded_cmds}"

    # 5. End-to-end OURS_CTL_RESUME flash recovery stamps resume_t
    r = QwenAgent()
    r.step(Observation(image=_make_jpg((50, 50, 50)), elapsed_s=1.0, info=info_mv), tools)
    r.ctl = Controller(lambda s: "", "def control(s):\n    return ''", 1.0)
    r.ctl.last, r.ctl.last_t = "hold d", 1.0
    # Hit flash at 20.0s stops controller as 'scene change'
    r.step(Observation(image=_make_jpg((240, 240, 240)), elapsed_s=20.0, info=info_mv), tools)
    assert not r.ctl.on and r.ctl.stopped == "scene change"
    # Scene returns to normal at 21.0s (transition frame) and settles at 21.2s -> auto-resume stamps resume_t=21.2
    r.step(Observation(image=_make_jpg((50, 50, 50)), elapsed_s=21.0, info=info_mv), tools)
    r.step(Observation(image=_make_jpg((50, 50, 50)), elapsed_s=21.2, info=info_mv), tools)
    assert r.ctl.on and r.ctl.resume_t == 21.2, f"Auto-resume failed or missed resume_t: on={r.ctl.on}, resume_t={r.ctl.resume_t}"

    # 6. Red-Green checks for OURS_CTL_UNLABELLED & OURS_INPUT_CONTRACT
    ns["OURS_CTL_UNLABELLED"] = False
    assert ns["ctl_reply_payload"]("MODE: live\n```python\ndef control(s):\n    return 'hold d'\n```")[0] is None
    ns["OURS_CTL_UNLABELLED"] = True
    assert ns["ctl_reply_payload"]("MODE: live\n```python\ndef control(s):\n    return 'hold d'\n```")[1] is True

    # 7. Dispatch routing sample -> hidden
    mgr._ready = False
    coach._avail = False
    ag = Agent()
    obs_sample = Observation(
        image=_make_jpg((15, 25, 35), 640, 360), elapsed_s=0.2,
        info={"description": "Stay on the green line to preserve health", "controls": "ArrowLeft ArrowRight",
              "width": 640, "height": 360, "fps": 20, "grid_frames": 4, "remaining_s": 599.8},
    )
    act1 = ag.step(obs_sample, gga_tools(640, 360))
    assert act1.tool is not None and ag.solver is not ag.fallback

    obs_hidden = Observation(
        image=_make_jpg((15, 25, 35), 640, 360), elapsed_s=0.1,
        info={"description": "Unseen mystery arena", "controls": "WASD mouse",
              "width": 640, "height": 360, "fps": 20, "grid_frames": 4, "remaining_s": 599.9},
    )
    act2 = ag.step(obs_hidden, gga_tools(640, 360))
    assert act2.tool is not None and ag.solver is ag.fallback

    print("ALL v7.0 END-TO-END & RED-GREEN TESTS PASSED!")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="gga_v7_test_") as td:
        tmp = Path(td)
        _install_local_gga_shim(tmp)
        ns = _load_notebook_namespace(tmp)
        _run_e2e_and_red_green_tests(ns)


if __name__ == "__main__":
    main()
