"""Single clip process supervision and delivery."""
from pathlib import Path
import fcntl
import os
import subprocess
import time
import comfy.model_management
from .process_control import stop_supervisor
from .sampling_progress import SamplingProgress
from .. import ROOT, VIDEOS

def run_complete(supervisor, job, timeout_minutes):
    from comfy.utils import ProgressBar

    control = Path(f'/run/user/{os.getuid()}/qwen-builder')
    control.mkdir(parents=True, exist_ok=True)
    with (control/'control.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('其他服務正在切換，請稍後再試。') from exc
        busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
            '--format=csv,noheader,nounits'], text=True, timeout=5).strip()
        if busy:
            raise RuntimeError('顯卡有其他任務；不會停止其他工作。')
        command = [str(ROOT/'.venv/bin/python'), '-u', str(supervisor), str(job)]
        sampling = SamplingProgress(job)
        bar = ProgressBar(sampling.total)
        bar.update_absolute(0)
        log_path = job/'run.log'
        with log_path.open('w') as log, log_path.open('r', encoding='utf-8', errors='replace') as events:
            process = subprocess.Popen(command,
                env=dict(os.environ, H3_ROOT=str(ROOT), H3_CONTROL_LOCK_FD=str(lock.fileno())),
                pass_fds=(lock.fileno(),),
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic()+timeout_minutes*60
                while True:
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    try:
                        code = process.wait(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        steps = sampling.read(events)
                        if steps > bar.current:
                            bar.update_absolute(steps)
                        if time.monotonic() > deadline:
                            raise TimeoutError('超過等待上限，已停止本次生成任務。')
                if code:
                    from .delivery_status import generation_failure, published_after_cleanup
                    if not published_after_cleanup(job, VIDEOS):
                        raise RuntimeError(generation_failure(job))
                bar.update_absolute(sampling.total)
            finally:
                stop_supervisor(process)
