"""Optional Qwen translation (``"mt_backend": "qwen"``) with Opus-MT as the fallback.

The model runs in a local ``llama-server`` child process (see ``llm_translate.py``). Anything that
goes wrong - server missing, slow, crashed, or an answer that isn't English - falls back to Opus-MT
for that phrase, and repeated failures turn Qwen off for the rest of the session.
"""

import re
import sys

MAX_FAILURES = 3  # in a row, then Qwen stays off
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


class FallbackTranslator:
    """Same interface as ``mt.TextTranslator``. ``primary`` is tried first, then ``fallback``."""

    def __init__(self, primary, fallback, glossary=None, log=print):
        self.primary = primary
        self.fallback = fallback
        self.glossary = glossary
        self.log = log
        self.languages = fallback.languages
        self._failures = 0

    def supports(self, lang):
        return self.fallback.supports(lang)

    def preload(self):
        self.fallback.preload()

    def translate(self, text, lang):
        if self.primary is not None and self.primary.supports(lang):
            try:
                src = self.glossary.apply(text, lang) if self.glossary is not None else text
                out = " ".join(self.primary.translate(src, lang).split())
                if out and not CJK.search(out):
                    self._failures = 0
                    return self.glossary.repair(src, out) if self.glossary is not None else out
                self._failed("no English answer")
            except Exception as e:  # server died, timed out, bad reply: keep working
                self._failed(e)
        return self.fallback.translate(text, lang)

    def _failed(self, why):
        self._failures += 1
        if self._failures >= MAX_FAILURES:
            self.log(f"Qwen translation turned off ({why}); using Opus-MT.")
            primary, self.primary = self.primary, None
            try:
                primary.close()
            except Exception as e:
                self.log(f"Could not stop the Qwen server cleanly ({e}).")


def tie_to_this_process(proc, log=print):
    """Windows: kill ``proc`` when this process ends for any reason, including a forced stop.

    Without it a force-killed translator would leave llama-server running (~1 GB RAM).
    """
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = (job and k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
          and k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))))
    if not ok:
        log(f"Could not tie the Qwen server to this process (error {ctypes.get_last_error()}).")
    return job  # the handle closes, and the server is killed, when this process ends


def load_qwen(root, languages, threads, log):
    """Start Qwen, or return None (and say why) so Opus-MT is used alone."""
    try:
        from llm_translate import LLMTranslator

        llm = LLMTranslator(root, languages, threads=threads, log=log)
        llm.preload()
        llm._job = tie_to_this_process(llm._proc, log)
        return llm
    except Exception as e:  # module, server or model missing, start timeout
        log(f"Qwen translation unavailable ({e}); using Opus-MT.")
        return None
