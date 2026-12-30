#!/usr/bin/env python3
"""Local offline test harness for notebooks/v6-hybrid-looks-lab/gga-v6-hybrid-looks-lab.ipynb.

Extracts and executes the real notebook cells (Agent, lab_worker.py, Lab, o1/*, solvers/*,
Dispatch, and the embedded _run_v6_unit_tests()) inside a temporary working directory with a
mocked SGLang backend, then verifies all 5 Review Focus cases and red-green flag toggles.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
NB_PATH = Path(__file__).resolve().parent / "gga-v6-hybrid-looks-lab.ipynb"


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


def _load_notebook_namespace(tmp: Path) -> dict:
    nb = json.loads(NB_PATH.read_text())
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    # Provide lightweight shims for Config/SGLang/Backend globals before executing Agent/Lab/o1/Solvers/Tests
    import contextlib, re, time, random, threading, subprocess, select, struct, pickle
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    class _MockBackend:
        timing = dict(
            ACT_SECONDS=0.25, PLAN_SECONDS=2.5, PLAN_EVERY_S=15.0, PLAN_MIN_GAP_S=6.0,
            ACT_MAX_TOKENS=56, PLAN_MAX_TOKENS=1000,
        )
        def __init__(self, *args, **kwargs):
            pass
        def generate(self, *args, **kwargs):
            return "skip"

    class _MockManager:
        state = "mock"
        backend = _MockBackend()
        timing = _MockBackend.timing
        _ready = False
        def ready(self):
            return self._ready
        def generate(self, *args, **kwargs):
            return "skip"

    class _MockCoach:
        def available(self):
            return False
        def start(self, req):
            raise RuntimeError("mock coach should not run in offline unit tests")

    ns: dict = {
        "__name__": "__main__",
        "os": os, "sys": sys, "time": time, "io": io, "json": json, "re": re,
        "random": random, "threading": threading, "subprocess": subprocess,
        "contextlib": contextlib, "Path": Path,
        "RERUN": False,
        "FULL_COMMIT": False,
        "USE_SOLVERS": True,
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
        "CoachConvo": type("CoachConvo", (), {"__init__": lambda self: setattr(self, "messages", []) or setattr(self, "tokens", 0) or setattr(self, "trims", 0) or setattr(self, "turns", 0)}),
        "FlashNextBackend": _MockBackend,
        "MANAGER": _MockManager(),
        "BACKGROUND_COACH": _MockCoach(),
    }

    # Execute cells starting after Backend cell (index >= 3 in code_cells) up to before Serve cell (last code cell)
    # Identify by content so cell-index changes never silently skip anything.
    for idx, src in enumerate(code_cells):
        if "GGAInferenceServer" in src:
            continue
        if "_prepare_flashnext" in src or "class FlashNextBackend" in src:
            continue
        if "NOTEBOOK_START_TIME = time.time()" in src:
            continue

        # Redirect /kaggle/working paths to tmp
        patched = src.replace("/kaggle/working", str(tmp))
        lines = patched.splitlines()
        if lines and lines[0].startswith("%%writefile "):
            target = Path(lines[0].split(None, 1)[1].strip())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(lines[1:]) + "\n")
            continue

        # Execute cell code in shared namespace
        exec(compile(patched, f"<nb-code-cell-{idx}>", "exec"), ns)

    return ns


def _run_extra_review_focus_tests(ns: dict) -> None:
    from gga.protocol import Observation, tools as gga_tools

    QwenAgent = ns["QwenAgent"]
    Agent = ns["Agent"]
    _lab_due = ns["_lab_due"]
    _lab_tick = ns["_lab_tick"]
    _lab_ledger = ns["_lab_ledger"]
    LAB_MIN_FRAMES = ns["LAB_MIN_FRAMES"]
    LAB_EMPTY_GAP_S = ns["LAB_EMPTY_GAP_S"]
    LAB_EMPTY_GAP_LONG_S = ns["LAB_EMPTY_GAP_LONG_S"]

    # Review Focus #1: Stepped backoff 20s -> 30s on consecutive empty Lab rounds for SCORE:? games
    class _DoneFut:
        def __init__(self, res):
            self._res = res
        def done(self):
            return True
        def result(self):
            return self._res

    a = QwenAgent()
    a.notes = "SCREEN: Active field\nPLAN: survive"
    a.journal.append((10.0, {"MODE": "live"}))
    dummy_view = np.zeros((64, 64, 3), dtype=np.uint8)
    for i in range(LAB_MIN_FRAMES):
        a.lab_rec.append((10.0 + 0.2 * i, dummy_view, "hold d"))

    # Empty round 1 at el=30.0 -> lab_next_ok = 30 + 20 = 50
    a.lab_fut = (_DoneFut(None), a.game_epoch, 26.0, None)
    _lab_tick(a, 30.0)
    assert a.lab_empty_streak == 1 and a.lab_next_ok == 30.0 + LAB_EMPTY_GAP_S
    assert not _lab_due(a, 49.0), "Lab re-armed before 20s empty backoff"
    assert _lab_due(a, 50.5), "Lab did not re-arm after 20s empty backoff"

    # Empty round 2 at el=55.0 -> stepped backoff 30s -> lab_next_ok = 85
    a.lab_fut = (_DoneFut(None), a.game_epoch, 51.0, None)
    _lab_tick(a, 55.0)
    assert a.lab_empty_streak == 2 and a.lab_next_ok == 55.0 + LAB_EMPTY_GAP_LONG_S
    assert not _lab_due(a, 80.0), "Lab re-armed before 30s stepped backoff"
    assert _lab_due(a, 86.0), "Lab did not re-arm after 30s stepped backoff"

    # Score rise resets empty streak
    a.scores.append((86.0, "Score: 10"))
    _lab_ledger(a, 86.0)
    a.scores.append((90.0, "Score: 25"))
    _lab_ledger(a, 90.0)
    assert a.lab_empty_streak == 0 and a.lab_rise == 90.0

    # End-to-end Dispatch + StartStepAgent routing across 2 games (sample -> hidden)
    ag = Agent()
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), (15, 25, 35)).save(buf, format="JPEG")
    jpg = buf.getvalue()
    obs_sample = Observation(
        image=jpg, elapsed_s=0.2,
        info={"description": "Stay on the green line to preserve health", "controls": "ArrowLeft ArrowRight",
              "width": 640, "height": 360, "fps": 20, "grid_frames": 4, "remaining_s": 599.8},
    )
    act1 = ag.step(obs_sample, gga_tools(640, 360))
    assert act1.tool is not None and ag.solver is not ag.fallback, "Sample game did not route to pixel solver"

    obs_hidden = Observation(
        image=jpg, elapsed_s=0.1,  # lower elapsed_s -> new game trigger
        info={"description": "Unseen mystery puzzle arena", "controls": "WASD mouse",
              "width": 640, "height": 360, "fps": 20, "grid_frames": 4, "remaining_s": 599.9},
    )
    act2 = ag.step(obs_hidden, gga_tools(640, 360))
    assert act2.tool is not None and ag.solver is ag.fallback, "Hidden game did not route to StartStepAgent(V6Agent)"
    assert ag.fallback.steps == 1 and ag.fallback.gemma.steps >= 0, "StartStepAgent did not execute cleanly"

    # Review Focus #2: Exception in Lab fut.result() triggers backoff AND resets poisoned lab_convo
    class _FailFut:
        def done(self):
            return True
        def result(self):
            raise RuntimeError("simulated SGLang 500 timeout")

    a.lab_convo = {"messages": [{"role": "user", "content": "dangling"}], "tokens": 500}
    a.lab_fut = (_FailFut(), a.game_epoch, 91.0, None)
    errs_before = ns["OURS_STATS"]["lab_errors"]
    _lab_tick(a, 95.0)
    assert ns["OURS_STATS"]["lab_errors"] == errs_before + 1
    assert a.lab_empty_streak == 1 and a.lab_next_ok == 95.0 + LAB_EMPTY_GAP_S
    assert a.lab_convo["messages"] == [], "lab_convo was not reset after fut.result() exception"

    # Review Focus #5b: menu_alternative does not double-send pending 'tap Enter'
    menu_alt = ns["menu_alternative"]
    hist = [
        {"t": 1.0, "cmd": "click 500 500", "change": 0.0, "active": 0.0, "key": "mk"},
        {"t": 2.0, "cmd": "click 500 500", "change": 0.0, "active": 0.0, "key": "mk"},
        {"t": 3.0, "cmd": "click 500 500", "change": 0.0, "active": 0.0, "key": "mk"},
        {"t": 4.0, "cmd": "tap Enter", "change": None, "active": 0.0, "key": "mk"},
    ]
    assert menu_alt("mk", "click 500 500", hist, 4, True) == "tap Space", "menu_alternative double-sent pending tap Enter"

    # Red-Green verification: confirm toggling v6 flags actually disables guards (proves tests aren't vacuous)
    ns["OURS_SAFE_CTL_SWAP"] = False
    c = QwenAgent()
    c.last_elapsed = 10.0
    c.ctl_vnow = np.zeros((64, 64, 3), dtype=np.int16)
    c.ctl_samples.clear()
    c._ctl_advice('CODE:\n```python\ndef control(s):\n    return "hold d"\n```', owner="coach")
    orig_c = c.ctl
    assert orig_c is not None and orig_c.on
    c._ctl_advice('CODE:\n```python\ndef control(s):\n    return 1 / 0\n```', owner="coach")
    assert c.ctl is not orig_c, "OURS_SAFE_CTL_SWAP=False should have allowed untested bad replacement with empty ctl_samples"
    ns["OURS_SAFE_CTL_SWAP"] = True
    c.ctl = orig_c
    c._ctl_advice('CODE:\n```python\ndef control(s):\n    return 1 / 0\n```', owner="coach")
    assert c.ctl is orig_c, "OURS_SAFE_CTL_SWAP=True failed to protect active controller"

    ns["OURS_DIGIT_KEYS"] = False
    assert ns["parse_program"]("tap 4 2") != [{"op": "tap", "key": "Digit4", "n": 2}], "OURS_DIGIT_KEYS flag ineffective"
    ns["OURS_DIGIT_KEYS"] = True
    assert ns["parse_program"]("tap 4 2") == [{"op": "tap", "key": "Digit4", "n": 2}]

    ns["OURS_MENU_RECOVERY"] = False
    b = QwenAgent()
    b.frozen = 4
    for i, cmd in enumerate(("tap ArrowLeft", "tap ArrowRight", "tap ArrowLeft", "tap ArrowRight")):
        b.log.append({"t": float(i), "cmd": cmd, "change": 0.0, "active": 0.0, "key": "k", "ops": None})
    assert not b._looping(), "OURS_MENU_RECOVERY flag ineffective on A-B-A-B"
    ns["OURS_MENU_RECOVERY"] = True
    assert b._looping()

    ns["OURS_TURN_RACE"] = False
    b.last_elapsed, b.plan_t = 5.0, 1.0
    b.plan_size, b.plan_box, b.box = (960, 540), None, None
    b.plan_view = np.zeros((54, 96), dtype=np.float32)
    b.prev_small = b.plan_view.copy()
    b.prev_small[25:30, 46:51] = 0.65
    b.log.clear()
    b.log.append({"t": 2.0, "source": "act", "ops": ns["parse_program"]("click 500 500"), "change": 0.003})
    assert not b._turn_already_played(ns["parse_program"]("click 500 500")), "OURS_TURN_RACE flag ineffective"
    ns["OURS_TURN_RACE"] = True
    assert b._turn_already_played(ns["parse_program"]("click 500 500"))

    # v6.1 Red-Green: OURS_CTL_PENDING_PRESS and OURS_TURN_SCENE_GUARD
    p = QwenAgent()
    p.ctl = ns["Controller"](lambda s: "hold a", 'def control(s):\n    return "hold a"', 10.0)
    p.ctl.last, p.ctl.last_t = "hold d 300; tap Space", 10.0
    p.last_tool = "sequence"
    p.run_entry = {"t": 10.0, "commit": 0.5}
    p.commit_until = 10.5
    obs_seq = Observation(
        image=b"", elapsed_s=10.2, frame=204, program_left_s=0.3,
        held={"keys": ["d"], "buttons": [], "pointer": None},
        program=[
            {"keys": ["d"], "buttons": [], "x": None, "y": None, "start_frame": 200, "end_frame": 206},
            {"keys": ["Space"], "buttons": [], "x": None, "y": None, "start_frame": 206, "end_frame": 208},
        ],
        info={"fps": 20},
    )
    ns["OURS_CTL_PENDING_PRESS"] = False
    assert not p._pending_press(obs_seq, 10.2), "OURS_CTL_PENDING_PRESS flag ineffective"
    ns["OURS_CTL_PENDING_PRESS"] = True
    assert p._pending_press(obs_seq, 10.2), "OURS_CTL_PENDING_PRESS=True failed"

    # Verify OURS_TURN_SCENE_GUARD drops queued turn_ops on BIG_CHANGE
    t_ag = QwenAgent()
    buf_dark, buf_bright = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (320, 180), (5, 5, 5)).save(buf_dark, format="JPEG")
    Image.new("RGB", (320, 180), (250, 250, 250)).save(buf_bright, format="JPEG")
    obs_d = Observation(image=buf_dark.getvalue(), elapsed_s=1.0, info={"width": 320, "height": 180, "fps": 20, "grid_frames": 4})
    obs_b = Observation(image=buf_bright.getvalue(), elapsed_s=1.4, info={"width": 320, "height": 180, "fps": 20, "grid_frames": 4})
    t_ag.step(obs_d, gga_tools(320, 180))
    t_ag.turn_hold = True
    t_ag.turn_ops = ns["parse_program"]("click 500 500")
    t_ag.turn_t = 1.0
    dropped_before = ns["OURS_STATS"]["turn_scene_dropped"]
    t_ag.step(obs_b, gga_tools(320, 180))
    assert t_ag.turn_ops is None and ns["OURS_STATS"]["turn_scene_dropped"] == dropped_before + 1, "OURS_TURN_SCENE_GUARD failed to drop stale turn_ops on BIG_CHANGE"

    # v6.2 Red-Green checks: OURS_CTL_UNLABELLED, OURS_CTL_NP_CV2, OURS_MELEE_PULSE
    ns["OURS_CTL_UNLABELLED"] = False
    assert ns["ctl_reply_payload"]("MODE: live\n```python\ndef control(s):\n    return 'hold d'\n```")[0] is None
    ns["OURS_CTL_UNLABELLED"] = True
    assert ns["ctl_reply_payload"]("MODE: live\n```python\ndef control(s):\n    return 'hold d'\n```")[1] is True

    ns["OURS_CTL_NP_CV2"] = False
    fn_off, _ = ns["ctl_compile"]("def control(s):\n    return 'hold d' if np.mean(s.arr) >= 0 else 'hold a'\n")
    assert fn_off is not None
    _, err_off = ns["Controller"](fn_off, "", 1.0).call(np.zeros((32, 32, 3), dtype=np.int16), None, 1.0)
    assert err_off and "NameError" in err_off, f"OURS_CTL_NP_CV2=False should not expose np: {err_off!r}"
    ns["OURS_CTL_NP_CV2"] = True
    fn_on, _ = ns["ctl_compile"]("def control(s):\n    return 'hold d' if np.mean(s.arr) >= 0 else 'hold a'\n")
    out_on, err_on = ns["Controller"](fn_on, "", 1.0).call(np.zeros((32, 32, 3), dtype=np.int16), None, 1.0)
    assert out_on == "hold d" and not err_on, f"OURS_CTL_NP_CV2=True failed: {(out_on, err_on)}"

    if ns.get("_SAFE_CV2") is not None:
        fn_cv, _ = ns["ctl_compile"]("def control(s):\n    cv2.imread('/etc/passwd')\n    return 'hold d'\n")
        _, cv_err = ns["Controller"](fn_cv, "", 1.0).call(np.zeros((32, 32, 3), dtype=np.int16), None, 1.0)
        assert cv_err and "not allowed" in cv_err, f"cv2.imread was NOT blocked: {cv_err!r}"

    # End-to-end MeleePulse through QwenAgent.step()
    ns["MANAGER"]._ready = True
    try:
        m = QwenAgent()
        info_melee = {"description": "Brawl fighters in the ring", "controls": "AD move, quick attack J",
                      "width": 320, "height": 180, "fps": 20, "grid_frames": 4}
        m.step(Observation(image=buf_dark.getvalue(), elapsed_s=1.0, info=info_melee), gga_tools(320, 180))
        assert m.melee_pulse is not None and m.melee_pulse.buttons == ("j",)
        m.ctl = ns["Controller"](lambda s: "hold d+j", "def control(s):\n    return 'hold d+j'", 1.0)
        fires_before = ns["OURS_STATS"]["melee_pulse_fires"]
        act_m = m.step(Observation(image=buf_dark.getvalue(), elapsed_s=1.2, info=info_melee), gga_tools(320, 180))
        assert act_m.tool == "sequence" and len(act_m.params["steps"]) == 3
        assert act_m.params["steps"][0]["duration_ms"] == 100 and act_m.params["steps"][1]["keys"] == ["d"]
        assert ns["OURS_STATS"]["melee_pulse_fires"] == fires_before + 1
    finally:
        ns["MANAGER"]._ready = False

    print("ALL EXTRA REVIEW-FOCUS & RED-GREEN TESTS PASSED!")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="gga_v6_test_") as td:
        tmp = Path(td)
        _install_local_gga_shim(tmp)
        ns = _load_notebook_namespace(tmp)
        _run_extra_review_focus_tests(ns)


if __name__ == "__main__":
    main()
