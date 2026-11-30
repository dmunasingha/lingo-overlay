"""Global hotkeys through Windows' RegisterHotKey.

Deliberately not a keyboard hook (the ``keyboard`` package): with a low-level hook Windows
waits for this process on every key press system-wide, and a busy, below-normal-priority
process then delays the game's input. RegisterHotKey only notifies us about our own combos.
"""

import ctypes
import sys
import threading

from lingo_overlay.log import log

MODIFIERS = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8, "windows": 0x8}
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
KEYS = {
    "space": 0x20, "enter": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B, "backspace": 0x08,
    "insert": 0x2D, "delete": 0x2E, "home": 0x24, "end": 0x23, "page up": 0x21, "page down": 0x22,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, "pause": 0x13,
    **{f"f{i}": 0x6F + i for i in range(1, 25)},
    **{c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz0123456789"},
}


def parse_hotkey(spec):
    """'ctrl+alt+t' -> (modifier flags, virtual key code). ValueError if not understood."""
    *mods, key = [p.strip().lower() for p in spec.split("+")]
    try:
        flags = 0
        for m in mods:
            flags |= MODIFIERS[m]
        return flags, KEYS[key]
    except KeyError as e:
        raise ValueError(f"unknown key {e.args[0]!r} in hotkey {spec!r}") from None


def _hotkey_loop(bindings):
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.RegisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
    user32.GetMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND,
                                   wintypes.UINT, wintypes.UINT)
    actions = {}
    for i, (spec, action) in enumerate(bindings, 1):
        try:
            flags, vk = parse_hotkey(spec)
        except ValueError as e:
            log(f"Hotkey ignored: {e}")
            continue
        # Registered for this thread (no window), so the messages arrive in its queue.
        if user32.RegisterHotKey(None, i, flags | MOD_NOREPEAT, vk):
            actions[i] = action
        else:
            log(f"Hotkey {spec} unavailable: another program uses it "
                f"(error {ctypes.get_last_error()})")
    msg = wintypes.MSG()
    while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        if msg.message == WM_HOTKEY and msg.wParam in actions:
            actions[msg.wParam]()


def setup_hotkeys(cfg, state, ui_q, tts_q):
    def toggle():
        state["enabled"] = not state["enabled"]
        msg = "Translator ON" if state["enabled"] else "Translator OFF"
        log(msg)
        ui_q.put(("status", msg))

    def voice():
        state["voice"] = not state["voice"]
        msg = "English voice ON" if state["voice"] else "English voice OFF"
        log(msg)
        ui_q.put(("status", msg))

    def replay():
        if state["last"]:
            lang, text, speaker = state["last"]
            ui_q.put(("sub", lang, text, speaker))
            tts_q.put(text)

    def quit_():
        log("Quitting...")
        state["quit"] = True

    if sys.platform != "win32":
        log("Hotkeys are only available on Windows.")
        return
    bindings = [(cfg.hotkey_toggle, toggle), (cfg.hotkey_voice, voice),
                (cfg.hotkey_replay, replay), (cfg.hotkey_quit, quit_)]
    threading.Thread(target=_hotkey_loop, args=(bindings,), daemon=True).start()
