"""Explicit production profiles; cache/compile accelerators remain disabled."""
MODES = ('standard',)
DEFAULT_MODE = 'standard'


def validate_sampling_config(config):
    from pika_profile import validate
    return validate(config)


def configure(config, mode, root):
    if mode not in MODES:
        raise ValueError('DPCache is disabled by user request; use standard')
    validate_sampling_config(config)
    resident_blocks = config.get('h3_resident_blocks', 0)
    if type(resident_blocks) is not int or resident_blocks not in (0, 1):
        raise ValueError('Production block offload supports 0 or 1 resident block')
    config.update(h3_acceleration_mode='standard', feature_caching='NoCaching',
                  use_compile=False, vae_use_compile=False, cpu_offload=True,
                  offload_granularity='block', cpu_offload_layout='per_tensor',
                  h3_resident_blocks=resident_blocks, dit_prepost_resident=False, warmup=False)
    for key in list(config):
        if key.startswith('dpcache_') or key in ('h3_cache_device', 'offload_resident_blocks'):
            config.pop(key)
    return config


