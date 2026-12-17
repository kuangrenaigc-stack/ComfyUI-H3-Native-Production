import torch
from loguru import logger

from lightx2v.common.offload.manager import WeightAsyncStreamManager
from lightx2v.models.networks.minimax_h3.infer.transformer_infer import MiniMaxH3TransformerInfer
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


class MiniMaxH3OffloadTransformerInfer(MiniMaxH3TransformerInfer):
    """Run H3 blocks through the same double-buffered prefetch path as Wan."""

    def __init__(self, config):
        super().__init__(config)
        offload_granularity = config.get("offload_granularity", "model")
        if offload_granularity == "block":
            self.offload_manager = WeightAsyncStreamManager(offload_granularity="block")
            self.infer_func = self.infer_with_blocks_offload
        elif offload_granularity != "model":
            raise NotImplementedError(f"MiniMax-H3 does not support offload_granularity={offload_granularity!r}")

    def get_compile_block_key(self, block_idx, block):
        # block offload
        if hasattr(self, "offload_manager"):
            return id(block)
        # model offload
        return super().get_compile_block_key(block_idx, block)

    def infer_with_blocks_offload(self, blocks, hidden_states, pre_infer_out):
        num_blocks = len(blocks)
        current_stream = torch_device_module.current_stream()
        use_default_cuda_stream = AI_DEVICE == "cuda" and self.video_memory_profile
        if use_default_cuda_stream:
            compute_stream = torch_device_module.default_stream()
        else:
            compute_stream = self.offload_manager.compute_stream
        compute_stream.wait_stream(current_stream)

        first_streamed = 0
        if self.config.get("h3_resident_blocks", 0):
            if not use_default_cuda_stream or num_blocks < 2:
                raise ValueError("One resident H3 block requires the CUDA video-memory profile and block offload")
            if not getattr(self, "_first_block_is_resident", False):
                blocks[0].to_cuda()
                self._first_block_is_resident = True
                logger.info("H3 block 0 resident on GPU; blocks 1..{} use CPU offload", num_blocks - 1)
            if self.offload_manager.need_init_first_buffer:
                self.offload_manager.prefetch_weights(1, blocks)
                self.offload_manager.swap_blocks()
                self.offload_manager.need_init_first_buffer = False
            with torch_device_module.stream(compute_stream):
                self.block_idx = 0
                hidden_states = self.run_block(0, blocks[0], hidden_states, pre_infer_out)
            first_streamed = 1

        for block_index in range(first_streamed, num_blocks):
            if self.offload_manager.need_init_first_buffer:
                self.offload_manager.init_first_buffer(blocks)

            next_block_index = block_index + 1 if block_index + 1 < num_blocks else first_streamed
            self.offload_manager.prefetch_weights(next_block_index, blocks)
            block = self.offload_manager.cuda_buffers[0]
            self.block_idx = block_index
            if AI_DEVICE == "xpu":
                # Match Wan's XPU offload path: overlap the next weight copy on
                # the load stream with current-block compute on the default
                # stream, then let swap_blocks() perform the device-wide sync.
                hidden_states = self.run_block(block_index, block, hidden_states, pre_infer_out)
            else:
                with torch_device_module.stream(compute_stream):
                    hidden_states = self.run_block(block_index, block, hidden_states, pre_infer_out)
                if use_default_cuda_stream:
                    # Finish work on the active slot before it becomes the next prefetch destination.
                    compute_stream.synchronize()
            self.offload_manager.swap_blocks()

        return hidden_states
