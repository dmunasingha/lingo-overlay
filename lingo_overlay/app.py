"""Wiring: the capture, translate and TTS threads, hotkeys, and the overlay."""

import queue
import sys
import threading
import time
from collections import deque

from lingo_overlay import ROOT, perf_limits
from lingo_overlay.asr import load_model
from lingo_overlay.audio.capture import capture_loop, print_devices
from lingo_overlay.chatlog import ChatLog
from lingo_overlay.config import ConfigError, load_config
from lingo_overlay.hotkeys import setup_hotkeys
from lingo_overlay.langid import lid_gate, load_lid
from lingo_overlay.log import log
from lingo_overlay.speakers import load_voice_tracker
from lingo_overlay.tts import tts_loop
from lingo_overlay.ui import Overlay


def translate_loop(cfg, seg_q, ui_q, tts_q, state):
    log(f"Loading Whisper '{cfg.model}' ({cfg.backend}, {cfg.cpu_threads} CPU threads)...")
    model = load_model(cfg)
    lid = load_lid(cfg)
    lid_conf = float(cfg.lid_confidence)
    voices = load_voice_tracker(cfg, ROOT, log)
    chat = ChatLog(ROOT / "logs") if cfg.chat_log else None
    if chat:
        log(f"Chat log: {chat.path}")
    log("Model ready. Listening for speech...")
    ui_q.put(("status", "Translator ready"))
    skip = {s.lower() for s in cfg.skip_languages}
    skip_thr = cfg.skip_threshold
    min_lang_prob = cfg.min_language_prob

    max_lag = cfg.max_subtitle_lag_s
    backlog = deque(maxlen=30)  # phrases that fell behind: translated when idle, for the log only

    while not state["quit"]:
        late = False
        try:
            audio, t_end = seg_q.get(timeout=0.05 if backlog else 0.5)
        except queue.Empty:
            if not backlog:
                continue
            audio, t_end = backlog.popleft()
            late = True
        # Keep latency low: if phrases piled up, set the oldest ones aside.
        while not late and seg_q.qsize() > 2:
            if chat and max_lag:
                backlog.append((audio, t_end))
            audio, t_end = seg_q.get_nowait()
        if not state["enabled"]:
            backlog.clear()
            continue

        t0 = time.time()
        if lid is not None and skip:
            drop, lang, prob = lid_gate(lid, audio, skip, lid_conf)
            if drop:
                log(f"skip  ({lang} {prob:.0%}, fast LID, {time.time() - t0:.2f}s)")
                continue
        lang, prob, text = model.run(audio, skip, skip_thr, min_lang_prob)
        subtitle = text is not None
        if (text is None and chat and cfg.chat_log_skipped and lang in skip
                and prob >= min_lang_prob):
            text = model.translate(audio, lang)  # English: just the transcript, for the log
        if text is None:
            log(f"skip  ({lang} {prob:.0%}, {time.time() - t0:.2f}s)")
            continue
        lag = time.time() - t_end
        late = late or bool(max_lag and lag > max_lag)
        voice = None
        if voices is not None:
            voice, _ = voices.identify(audio)
        if chat:
            chat.write(t_end - len(audio) / 16000, voice, lang,
                       f"{text}  (late, not shown)" if late and subtitle else text,
                       getattr(model, "last_source", None))
        if not subtitle:
            log(f"{voice or ''} [{lang.upper()} {prob:.0%}] {text}   (logged only)")
            continue

        if late:
            log(f"{voice or ''} [{lang.upper()} {prob:.0%}] {text}   ({lag:.1f}s late, logged only)")
            continue
        heard = getattr(model, "last_source", None)
        log(f"{voice + ' ' if voice else ''}[{lang.upper()} {prob:.0%}] {text}   "
            f"(took {time.time() - t0:.2f}s, {lag:.2f}s after speech ended)"
            + (f"   heard: {heard}" if heard else ""))
        state["last"] = (lang, text)
        ui_q.put(("sub", lang, text))
        if state["voice"]:
            tts_q.put(text)


def main():
    try:
        cfg = load_config()
    except ConfigError as ex:
        raise SystemExit(str(ex)) from None
    perf_limits.apply(cfg, log)
    state = {"enabled": True, "voice": cfg.voice_enabled, "quit": False, "last": None}
    seg_q, ui_q, tts_q = queue.Queue(), queue.Queue(), queue.Queue()

    log(f"Hotkeys: toggle={cfg.hotkey_toggle}  voice={cfg.hotkey_voice}  "
        f"replay={cfg.hotkey_replay}  quit={cfg.hotkey_quit}")
    log(f"Skipping languages: {', '.join(cfg.skip_languages)}")

    for target, args in (
        (capture_loop, (cfg, seg_q, state)),
        (translate_loop, (cfg, seg_q, ui_q, tts_q, state)),
        (tts_loop, (cfg, tts_q, state)),
    ):
        threading.Thread(target=target, args=args, daemon=True).start()
    setup_hotkeys(cfg, state, ui_q, tts_q)

    overlay = Overlay(cfg, ui_q, state)
    try:
        overlay.root.mainloop()
    except KeyboardInterrupt:
        pass
    state["quit"] = True


def cli(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--devices" in argv:
        print_devices()
        sys.exit(0)
    if "--settings" in argv:
        from lingo_overlay.ui.settings import open_settings
        open_settings()
        sys.exit(0)
    main()
