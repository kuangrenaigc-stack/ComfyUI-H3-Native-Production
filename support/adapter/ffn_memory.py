"""Release the fresh fused FFN projection before output projection; TP unchanged."""
import atexit
import json
import os
from pathlib import Path
import torch
import torch.nn.functional as F

MAX_CHUNK_TOKENS = 16_384

def _ff_chunk(weights,hidden_states):
    projected=weights.in_proj.apply(hidden_states)
    value,gate=projected.chunk(2,dim=-1)
    F.silu(gate,inplace=True)
    value.mul_(gate)
    activated=value.contiguous()
    # The two views otherwise retain the entire fused value+gate allocation
    # while the INT8 output projection allocates its own result/workspace.
    del value,gate,projected
    return weights.out_proj.apply(activated)

def low_memory_ff(weights,hidden_states,max_tokens=MAX_CHUNK_TOKENS):
    flat=hidden_states.reshape(-1,hidden_states.shape[-1])
    if flat.shape[0]<=max_tokens:
        return _ff_chunk(weights,hidden_states)
    output=torch.empty_like(flat)
    for start in range(0,flat.shape[0],max_tokens):
        end=min(start+max_tokens,flat.shape[0])
        chunk=_ff_chunk(weights,flat[start:end])
        output[start:end].copy_(chunk)
        del chunk
    return output.reshape(hidden_states.shape)

def install():
    from lightx2v.models.networks.minimax_h3.infer.transformer_infer import MiniMaxH3TransformerInfer
    count=[0]
    projections=[0]
    def ff(weights,x):
        count[0]+=1
        tokens = x.numel() // x.shape[-1]
        projections[0] += (tokens + MAX_CHUNK_TOKENS - 1) // MAX_CHUNK_TOKENS
        return low_memory_ff(weights,x)
    MiniMaxH3TransformerInfer._ff=staticmethod(ff)
    def report():
        path=Path(os.environ['H3_BENCH_JOB'])/f'ffn-memory-rank{os.environ.get("RANK","0")}.json'
        path.write_text(json.dumps(dict(calls=count[0],in_proj_calls=projections[0],
            out_proj_calls=projections[0],max_chunk_tokens=MAX_CHUNK_TOKENS,
            native_tp_projection_unchanged=True,weights_dtype_unchanged=True),indent=2))
    atexit.register(report)
