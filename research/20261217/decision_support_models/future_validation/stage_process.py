"""Stream subprocess output with honest heartbeat and interrupt cleanup."""
from datetime import datetime, timezone
import queue
import subprocess
import threading
import time


def run_stage(command, cwd, log_path, status_callback=None, interval=10, env=None):
    started = last_output = time.monotonic()
    proc = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, encoding='utf-8', errors='replace',
                            bufsize=1, env=env)
    messages = queue.Queue()

    def read_output():
        try:
            for line in proc.stdout:
                messages.put(line)
        finally:
            messages.put(None)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    last_status = -float('inf')
    with log_path.open('a', encoding='utf-8') as log:
        def emit(line):
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        emit('RUN: ' + ' '.join(map(str, command)) + '\n')
        try:
            ended = False
            while not ended:
                try:
                    line = messages.get(timeout=interval)
                    if line is None:
                        ended = True
                    else:
                        emit(line)
                        last_output = time.monotonic()
                except queue.Empty:
                    silence = time.monotonic()-last_output
                    emit(f'[HEARTBEAT] pid={proc.pid} alive={proc.poll() is None}, '
                         f'elapsed={time.monotonic()-started:.1f}s, no_output={silence:.1f}s; '
                         'liveness is NOT completed-row progress' +
                         ('; OUTPUT STALLED: inspect progress.json/debugger' if silence >= 120 else '') + '\n')
                now = time.monotonic()
                if status_callback and (ended or now-last_status >= interval):
                    status_callback(dict(pid=proc.pid, process_alive=proc.poll() is None,
                                         elapsed_seconds=round(now-started, 2),
                                         no_output_seconds=round(now-last_output, 2),
                                         heartbeat_at=datetime.now(timezone.utc).isoformat()))
                    last_status = now
            result = proc.wait()
            emit(f'[STAGE END] exit={result}, elapsed={time.monotonic()-started:.1f}s\n')
            if result:
                raise RuntimeError(f'Stage exited with {result}: {command[-1]} (see {log_path})')
        except BaseException:
            # Only our own child, only when this parent execution is cancelled.
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise
        finally:
            reader.join(timeout=1)
            proc.stdout.close()
