import torch.distributed as dist
import torch
import os

class DistributedSystem:
    def __init__(self):
        self.is_distributed = self._has_distributed_env()
        self.num_gpus = torch.cuda.device_count()
        self.rank = self.get_rank()
        self.world_size = self.get_world_size()
        self.local_rank = self.get_local_rank()

        if torch.cuda.is_available():
            if self.local_rank >= self.num_gpus:
                raise ValueError(
                    f"LOCAL_RANK={self.local_rank} but only {self.num_gpus} CUDA device(s) are visible."
                )
            torch.cuda.set_device(self.local_rank)

        if self.is_distributed and not dist.is_initialized():
            self.init()

        self.device = self.get_device()

    def _has_distributed_env(self):
        return (
            os.getenv("RANK") is not None
            and os.getenv("WORLD_SIZE") is not None
            and int(os.getenv("WORLD_SIZE", "1")) > 1
        )

    def get_device(self):
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{self.local_rank}")
        else:
            device = torch.device("cpu")
        return device

    def get_rank(self):
        return int(os.environ.get("RANK", 0))
    
    def get_world_size(self):
        return int(os.environ.get("WORLD_SIZE", 1))
        
    def get_local_rank(self):
        return int(os.environ.get("LOCAL_RANK", 0)) 
    
    def init(self):
        backend = os.getenv("DIST_BACKEND", "nccl" if torch.cuda.is_available() else "gloo")
        init_method = os.getenv("DIST_URL", "env://")

        dist.init_process_group(
            backend=backend,
            init_method=init_method,
        )
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)

        print(
            f"Rank {self.rank}/{self.world_size} "
            f"(local_rank {self.local_rank}) initialized with {backend} backend",
            flush=True,
        )
        dist.barrier()

    def setup_distributed(self):
        # Check if torch.distributed is available
        if not dist.is_available():
            raise RuntimeError("torch.distributed is not available.")
        if not self.is_distributed:
            return

        # Initialize process group if not already initialized
        if not dist.is_initialized():
            self.init()
        if torch.cuda.is_available():
            if self.world_size > self.num_gpus:
                # Multi-node runs can have world_size > local GPU count.  The
                # local rank is the only value that must fit visible devices.
                local_world_size = int(os.getenv("LOCAL_WORLD_SIZE", self.num_gpus))
                if local_world_size > self.num_gpus:
                    raise ValueError(
                        f"LOCAL_WORLD_SIZE={local_world_size} is greater than the "
                        f"number of visible GPUs {self.num_gpus}."
                    )
            torch.cuda.set_device(self.local_rank)
    
    def cleanup_distributed(self):
        """Destroys the default process group."""
        if dist.is_initialized():
            dist.destroy_process_group()
            print("Process group destroyed.")
    
    def get_setup(self):
        return {
            "device": self.device,
            "rank": self.rank,
            "world_size": self.world_size,
            "local_rank": self.local_rank,
            "is_distributed": self.is_distributed
        }

def is_main_process(rank=0):
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("RANK", rank)) == 0

def rank0_print(*args, **kwargs):
    if is_main_process():
        print(*args, flush=True, **kwargs)
