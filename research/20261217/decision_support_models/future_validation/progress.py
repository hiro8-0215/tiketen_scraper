"""Finite-work progress, distinct from a subprocess liveness heartbeat."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time


def process_alive(pid):
    """Read-only PID check; Windows os.kill(pid, 0) is NOT safe for this."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False if ctypes.get_last_error() in {87, 1168} else None
        try:
            code = wintypes.DWORD()
            return code.value == 259 if kernel.GetExitCodeProcess(handle, ctypes.byref(code)) else None
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return None


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        # Windows readers / antivirus can briefly hold the destination without
        # delete sharing. Retry only that transient sharing/access failure;
        # persistent failures remain fatal and the old JSON stays intact.
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as error:
                if getattr(error, 'winerror', None) not in {5, 32, 33} or attempt == 7:
                    raise
                time.sleep(0.01 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


class Progress:
    def __init__(self, path, interval=5):
        self.path = Path(path)
        self.interval = interval
        self.started = time.monotonic()
        self.phase('starting')

    def phase(self, stage, total=None):
        self.stage, self.total, self.done = stage, total, 0
        self.phase_started = time.monotonic()
        self.last_print = -float('inf')
        self.update(0, force=True)

    def update(self, done, force=False, status='running', **extra):
        if done < self.done or done < 0 or (self.total is not None and done > self.total):
            raise ValueError('Invalid or decreasing progress counter')
        self.done = done
        now = time.monotonic()
        if not force and done != self.total and now-self.last_print < self.interval:
            return
        elapsed = now-self.phase_started
        rate = done/elapsed if done and elapsed > 0 else None
        eta = (self.total-done)/rate if self.total is not None and rate else None
        value = dict(pid=os.getpid(), status=status, stage=self.stage, done=done,
                     total=self.total, phase_elapsed_seconds=round(elapsed, 2),
                     elapsed_seconds=round(now-self.started, 2),
                     rows_per_second=rate, estimated_remaining_seconds=eta,
                     updated_at=datetime.now(timezone.utc).isoformat(), **extra)
        atomic_json(self.path, value)
        count = f'{done}/{self.total}' if self.total is not None else 'count unavailable'
        remaining = f' ETA~{eta:.1f}s' if eta is not None else ' ETA unavailable'
        print(f'[{self.stage}] {status}: {count}, elapsed={elapsed:.1f}s{remaining}', flush=True)
        self.last_print = now

    def finish(self):
        self.update(self.done, force=True, status='completed')

    def fail(self, error):
        self.update(self.done, force=True,
                    status='cancelled' if isinstance(error, KeyboardInterrupt) else 'failed',
                    error=str(error))
