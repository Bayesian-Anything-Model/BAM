import torch 
import torch.nn as nn

import numpy as np
from typing import Union
from PIL import Image
import random
import cv2
import os
import math

import glob

def clean_wandb_file(n = 5, m=5):
    import wandb
    try:
        local_dir_run = wandb.run.dir
        list_folders = local_dir_run.split("/")
        run_folder_name = list_folders[-2] 
        images_files = sorted(glob.glob(f"wandb/{run_folder_name}/files/media/images/**/*.png"), key=os.path.getmtime)
        for old_file in images_files[:-n]:
            try:
                os.remove(old_file)
            except:
                pass
        images_files_progression = sorted(glob.glob(f"wandb/{run_folder_name}/files/media/images/*.png"), key=os.path.getmtime)
        for old_file_progress in images_files_progression[:-m]:
            try:
                os.remove(old_file_progress)
            except:
                pass
    except Exception as e:
        print(f"Error cleaning wandb files: {e}")

def seeded_randn(*args, seed=42, **kwargs):
    current_seed = torch.initial_seed()
    # torch.manual_seed(seed)
    result = torch.randn(*args, **kwargs)
    # torch.manual_seed(current_seed)
    return result

def set_seed(seed: int):
    # Set global random seeds for full reproducibility
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Ensure deterministic behavior for CUDA (slower but reproducible)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

# extract tensor from a list of tensor and reshape according a specific input shape
def extract_tensor(alphas:torch.Tensor,  t:Union[torch.Tensor, float, int], original_shape:torch.Size):
    # extract tensor at index t 
    alpha_t = alphas[t].float()
    # Reshape till (1,) becomes (1,1,1,1) if image is (B,C,H,W)
    while len(alpha_t.shape) < len(original_shape):
        alpha_t = alpha_t.unsqueeze(-1)
    # reshape to (B,1,1,1)
    if alpha_t.shape[0] != original_shape[0]:
        alpha_t = alpha_t.repeat(original_shape[0], *[1]*(len(original_shape)-1))
    return alpha_t

# save images
def save_images(dir, image, name):
    """Save an image to a specified directory with a given name."""
    
    if torch.is_tensor(image):
        image = tensor2uint(image)
    image_array = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(dir, name + '.png'), image_array)

    del image
    del image_array
    torch.cuda.empty_cache()

# convert torch tensor to uint
def tensor2uint(img):
    img = img.data.squeeze().float().clamp_(0, 1).cpu().numpy()
    if img.ndim == 3:
        img = np.transpose(img, (1, 2, 0))
    return np.uint8((img*255.0).round())

def scalar2tensor(sigma:Union[torch.Tensor, int, float], **kwargs):
    device = kwargs.get('device', 'cpu')
    if isinstance(sigma, (int, float)):
        sigma = torch.tensor(sigma).unsqueeze(0)
    if isinstance(sigma, torch.Tensor):
        if sigma.ndim > 1:
            sigma = sigma.flatten()[0]
        else:
            sigma = sigma.item()
        sigma = torch.tensor(sigma).unsqueeze(0)
    if batch_size := kwargs.get("batch_size", None):
        sigma = sigma.repeat(batch_size)
    return sigma.to(device)

def tensor2scalar(sigma:Union[torch.Tensor, int, float], **kwargs):
    device = kwargs.get('device', 'cpu')
    if isinstance(sigma, (int, float)):
        sigma = torch.tensor(sigma)
    if isinstance(sigma, torch.Tensor):
        if sigma.ndim > 1:
            sigma = sigma.flatten()[0]
        else:
            sigma = sigma.item()
        sigma = torch.tensor(sigma)
    return sigma.to(device)

def savesfig(x:Union[torch.Tensor, np.array], save_path:str="./", name:str="fig"):
    if torch.is_tensor(x):
        x=x.squeeze().cpu().numpy()
    if x.shape[0]==3:
        x = np.transpose(x, (1,2,0))
    img_uint8 = (x * 255).clip(0, 255).astype("uint8")
    Image.fromarray(img_uint8.astype("uint8")).save(f"{save_path}/{name}.png")

# --- welford class
class welford:
    def __init__(self, x, startit = 1):
        self.k = startit
        try:
            self.M = x.clone().detach()
        except:
            self.M = x.clone()
        self.S = 0

    # -- update new data
    def update(self, x):
        self.k += 1
        Mnext = self.M + (x - self.M) / self.k
        self.S += (x - self.M)*(x - Mnext)
        self.M = Mnext

    # -- get the posterior mean
    def get_mean(self):
        return self.M
    
    # -- get the posterior variance
    def get_var(self):
        return self.S/(self.k-1)


def to_wandb_image(img):
    import wandb
    if torch.is_tensor(img):
        img = img.detach().cpu()
    return wandb.Image(img)

