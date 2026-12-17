"""Decode committed sampled rows with native VAEs; no encoder or DiT is loaded."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from decode_checkpoint import can_resume


def build_decode_startup(folder, build_startup_config):
    root = Path(__file__).resolve().parents[1]
    return build_startup_config(dict(
        config_json=str(folder / 'phase-config.json'), model_cls='minimax_h3',
        model_variant='ref2av', task='ref2av', model_path=str(root / 'model-bf16')))


def decode(runner, state):
    for key, value in state['scheduler'].items():
        setattr(runner.scheduler, key, value)
    runner.request_height, runner.request_width, runner.request_num_frames = state['geometry']
    runner.gen_video, runner.gen_audio = runner.run_vae_decoder(state['video_rows'], state['audio_rows'])
    return runner.process_images_after_vae_decoder()


def main():
    import torch
    import torch.distributed as dist
    from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
    from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER
    from lightx2v.utils.set_config import build_startup_config
    from decode_memory import install

    folder = Path(sys.argv[1]).resolve(strict=True)
    config = json.loads((folder / 'phase-config.json').read_text())
    request = json.loads((folder / 'effective-request.json').read_text())
    if not can_resume(folder, config, request):
        raise ValueError('No matching committed decode checkpoint')
    rank = int(os.environ['RANK'])
    state = torch.load(folder / f'sampled-latents-rank{rank}.pt', map_location='cpu', weights_only=True)
    startup = build_decode_startup(folder, build_startup_config)
    PLATFORM_DEVICE_REGISTER[os.environ.get('PLATFORM', 'cuda')].init_parallel_env()
    try:
        torch.set_grad_enabled(False)
        install(postprocess_only=True)
        runner = MiniMaxH3Runner(startup)  # Constructor creates the scheduler, not model weights.
        runner.video_vae, runner.audio_vae = runner.load_vae()
        runner.input_info = SimpleNamespace(return_result_tensor=False, save_result_path=request['save_result_path'])
        decode(runner, state)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
