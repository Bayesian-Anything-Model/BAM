import torch
from torch.utils.data import DistributedSampler, Sampler
import math

def im_transform(x:torch.Tensor,*, min_pix=-1, max_pix=1, im_transform=True):
    if im_transform:
        return torch.clamp(2*x-1, min=min_pix, max=max_pix)
    else:
        return torch.clamp(x, min=0., max=1.)

def inv_im_transform(x:torch.Tensor,*, min_pix=0, max_pix=1, im_transform=True):
    if im_transform:
        return torch.clamp((x+1)/2., min=min_pix, max=max_pix)
    else:
        return torch.clamp(x, min=0., max=1.)
          
class DistributedWrapperSampler(DistributedSampler):
    def __init__(self, sampler, num_replicas=None, rank=None, shuffle=True, seed=0):
        self.sampler = sampler
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        
        # Calculate total samples after distribution
        if num_replicas is not None:
            self.total_size = len(sampler) * num_replicas 
        else:
            self.total_size = len(sampler)
    
    def __iter__(self):
        # Get indices from the base sampler
        indices = list(iter(self.sampler))
        
        # If shuffling is enabled, shuffle the indices
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            perm = torch.randperm(len(indices), generator=g).tolist()
            indices = [indices[i] for i in perm]
        
        # Pad indices to make them divisible by num_replicas
        if self.num_replicas is not None:
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * (padding_size // len(indices) + 1))[:padding_size]
            
            # Subset for this process
            indices = indices[self.rank:self.total_size:self.num_replicas]
        
        return iter(indices)
    
    def __len__(self):
        if self.num_replicas is not None:
            return len(self.sampler) // self.num_replicas
        return len(self.sampler)
    
    def set_epoch(self, epoch):
        """Set epoch for shuffling reproducibility"""
        self.epoch = epoch
        if hasattr(self.sampler, 'set_epoch'):
            self.sampler.set_epoch(epoch)


class DistributedRandomSampler(Sampler):
    """Shard one global random-sampled epoch across distributed ranks."""

    def __init__(
            self,
            data_source,
            num_samples: int,
            num_replicas: int,
            rank: int,
            replacement: bool = False,
            seed: int = 0,
        ):
        self.data_source = data_source
        self.global_num_samples = int(num_samples)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.replacement = bool(replacement)
        self.seed = int(seed)
        self.epoch = 0

        if self.global_num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        if self.num_replicas <= 0:
            raise ValueError("num_replicas must be positive.")
        if not 0 <= self.rank < self.num_replicas:
            raise ValueError(f"rank {self.rank} must be in [0, {self.num_replicas}).")

        self.num_samples = int(math.ceil(self.global_num_samples / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        n = len(self.data_source)
        if n <= 0:
            raise ValueError("DistributedRandomSampler requires a non-empty dataset.")

        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        if self.replacement:
            indices = torch.randint(high=n, size=(self.global_num_samples,), generator=generator).tolist()
        else:
            indices = []
            while len(indices) < self.global_num_samples:
                indices.extend(torch.randperm(n, generator=generator).tolist())
            indices = indices[:self.global_num_samples]

        padding_size = self.total_size - len(indices)
        if padding_size > 0:
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(padding_size / len(indices)))[:padding_size]

        indices = indices[self.rank:self.total_size:self.num_replicas]
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
