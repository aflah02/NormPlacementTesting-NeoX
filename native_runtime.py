"""Start a real singleton process group for standalone NeoX probes."""
from contextlib import contextmanager

import deepspeed
import torch.distributed as dist

from megatron import mpu


@contextmanager
def single_rank(backend):
    dist.init_process_group(backend, store=dist.HashStore(), rank=0, world_size=1)
    try:
        deepspeed.init_distributed(dist_backend=backend, auto_mpi_discovery=False)
        mpu.initialize_model_parallel(1)
        deepspeed.checkpointing.configure(mpu)
        mpu.model_parallel_cuda_manual_seed(31)
        yield
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
