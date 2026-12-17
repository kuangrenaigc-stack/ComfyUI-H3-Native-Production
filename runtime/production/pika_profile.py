"""Production policy for native15 -> learned2x -> SP2 Pika LCM suffix4."""
PROFILE = 'sp2-pika-15plus4-v1'
KNOTS = [1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0]
SP2 = {'tensor_p_size': 1, 'seq_p_size': 2, 'seq_p_attn_type': 'ulysses'}


def enabled(config):
    return config.get('h3_execution_profile') == PROFILE


def validate(config):
    if not enabled(config):
        raise ValueError('Unknown Pika production profile')
    parallel = config.get('parallel', {})
    if {k: v for k, v in parallel.items() if k != 'seq_p_head_parallel'} != SP2:
        raise ValueError('Pika production requires SP2')
    if config.get('enable_cfg', False):
        raise ValueError('Pika production keeps CFG disabled')
    stage = config.get('h3_sampling_stage', 'turbo')
    if stage == 'native-draft':
        if config.get('infer_steps') != 15 or config.get('lora_configs') or config.get('lora_dynamic_apply'):
            raise ValueError('Pika production first pass requires complete native15 without LoRA')
        if config.get('h3_step_update') != 'reference_blend' or config.get('scheduler_type') != 'reference_blend':
            raise ValueError('Native15 must retain reference_blend')
        if 'distilled_sigma_values' in config or parallel.get('seq_p_head_parallel', False):
            raise ValueError('Native15 uses its original grid and bulk SP2 attention')
    elif stage in ('turbo', 'turbo-final'):
        start = config.get('h3_cache_start_step', config.get('h3_resample_start'))
        if (config.get('infer_steps') != 6 or start != 2 or config.get('scheduler_type') != 'lcm'
                or config.get('distilled_sigma_values') != KNOTS
                or parallel.get('seq_p_head_parallel') is not True):
            raise ValueError('Pika final pass requires LCM six-step grid indices2-5 and head-pipelined SP2')
        loras = config.get('lora_configs', [])
        if (len(loras) != 1 or loras[0].get('strength') != 1.0 or loras[0].get('alpha') != 128
                or not str(loras[0].get('path', '')).endswith('/pika-h3-flex/ref2va/adapter.safetensors')
                or not config.get('lora_dynamic_apply')):
            raise ValueError('Pika final pass requires the native Ref2VA adapter, strength1 alpha128, dynamic branch')
    else:
        raise ValueError('Unknown production sampling stage')


def install_phase(config):
    """Install LCM before importing the continuation hook or native runners."""
    if enabled(config):
        validate(config)
        if config.get('h3_sampling_stage') == 'turbo-final':
            from pika.pika_hook import install
            install()
