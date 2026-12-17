"""Process-local pinned upstream LCM scheduler and matching cache-grid adapter."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
KNOTS = [1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0]
_INSTALLED = False


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    import lightx2v.models.schedulers.minimax_h3 as package
    name = 'lightx2v.models.schedulers.minimax_h3.scheduler'
    path = HERE / 'pika_scheduler.py'
    provenance = json.loads((HERE / 'upstream-compatibility.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != provenance['experiment_sha256']:
        raise RuntimeError('Pinned Pika scheduler file changed')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    original_class = module.MiniMaxH3Scheduler

    class AuditedScheduler(original_class):
        def prepare(self, *args, **kwargs):
            result = super().prepare(*args, **kwargs)
            if self.scheduler_type != 'lcm' or self.config.get('distilled_sigma_values') != KNOTS:
                raise RuntimeError('Pika production requires the exact six-step LCM grid')
            self._pika_steps = []
            self._pika_receipt = dict(
                scheduler_type=self.scheduler_type, knots=KNOTS,
                start_step_index=self.start_step_index,
                remaining_steps=self.infer_steps-self.start_step_index,
                actual_start_knot=KNOTS[self.start_step_index],
                video_sigmas=self.video_sigmas.tolist(), audio_sigmas=self.audio_sigmas.tolist(),
                initial_generator=str(self.generator.device),
                renoise_generator=str(self.renoise_generator.device),
                upstream_commit=provenance['upstream_commit'],
                upstream_arithmetic_unmodified=True, steps=self._pika_steps)
            self._write_pika_receipt()
            return result

        def _write_pika_receipt(self):
            folder = os.environ.get('H3_BENCH_JOB')
            if folder:
                (Path(folder) / ('pika-lcm-rank'+os.environ.get('RANK', '0')+'.json')).write_text(
                    json.dumps(self._pika_receipt, indent=2))

        def step_post(self):
            import torch
            result = super().step_post()
            finite = bool(torch.isfinite(self.video_latents).all() and torch.isfinite(self.audio_latents).all())
            self._pika_steps.append(dict(index=self.step_index, knot=KNOTS[self.step_index],
                                         video_sigma=float(self.video_sigmas[self.step_index]),
                                         audio_sigma=float(self.audio_sigmas[self.step_index]),
                                         re_noised=self.step_index < self.infer_steps-1, finite=finite))
            self._write_pika_receipt()
            if not finite:
                raise RuntimeError('Pika LCM produced nonfinite video/audio latents')
            return result

    module.MiniMaxH3Scheduler = AuditedScheduler
    package.scheduler = module
    package.MiniMaxH3Scheduler = AuditedScheduler
    # The installed cache builder predates custom knots. Retain its math and binding,
    # supplying the identical upstream knot calculation used by the scheduler.
    from lightx2v.models.networks.minimax_h3 import adaln_cache
    def schedule_for_cache(infer_steps, shift, device):
        return module._make_schedule(infer_steps, shift, device, KNOTS if infer_steps == 6 else None)
    adaln_cache._make_schedule = schedule_for_cache
    _INSTALLED = True
    return module
