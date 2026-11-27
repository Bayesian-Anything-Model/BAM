import torch 
import torch.nn as nn
import torch.nn.functional as F 
from transformers import AutoImageProcessor, AutoModel, AutoVideoProcessor, BitsAndBytesConfig
from huggingface_hub import login, whoami

from omegaconf import DictConfig


from dotenv import load_dotenv
import os
load_dotenv()

__EXTRACTORS__ = {}

def register_extractor(name:str):
    def wrapper(cls):
        if name.lower() in __EXTRACTORS__:
            raise ValueError(f"Cannot register duplicate feature extractor model: ({name})")
        else:
            __EXTRACTORS__[name.lower()]=cls
    return wrapper

def get_extractor(name, cfg, **kwargs):
    if name.lower() not in __EXTRACTORS__:
        raise ValueError(f"Feature extractor model {name} not found in registry")
    model_cls = __EXTRACTORS__[name.lower()]
    return model_cls(cfg, **kwargs)

# DINO is a self-supervised learning method for image representation learning.
@register_extractor(name="dino")
class DINOFeatureExtractor(nn.Module):
    def __init__(self, cfg:DictConfig, dtype:torch.dtype = torch.float16):
        super().__init__()
        self.cfg = cfg
        self.model_name = self.cfg.features.model_name
        self.resize_to = self.cfg.features.resize_to
        self.normalize_embeddings = self.cfg.features.normalize_embeddings
        self.return_features = self.cfg.features.return_feats
        self.name_feats = self.cfg.features.name_feats
        self.out_feats_channels = self.cfg.features.out_feats_channels
        self.dtype=dtype

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.model = self._load_model()
    
    def _load_model(self):
        import timm

        model = timm.create_model(
            self.model_name,          # e.g. "vit_large_patch16_dinov3.lvd1689m"
            pretrained=True,
            num_classes=0,
        )
        model.eval()

        def wrapper(inputs):
            model.to(inputs.device)
            feats = model(inputs)
            if feats.ndim < 3:
                feats = feats.unsqueeze(1)
            return feats

        return wrapper

    @torch.inference_mode()
    def forward(self, x:torch.Tensor):
        if self.resize_to is not None:
            x = F.interpolate(x, size=(self.resize_to, self.resize_to), mode='bilinear', align_corners=False)
            x = (x - self.mean) / self.std

        features = self.model(x)
        if self.normalize_embeddings:
            features = features / (features.norm(dim=-1, keepdim=True) + 1e-6) 

        return features
    
# IJEPA is a self-supervised learning method for image representation.   
@register_extractor(name="ijepa")
class IJEPAFeatureExtractor(nn.Module):
    def __init__(self, cfg, dtype:torch.dtype = torch.float16):
        super().__init__()
        self.cfg = cfg
        self.model_name = self.cfg.features.model_name
        self.resize_to = self.cfg.features.resize_to
        self.normalize_embeddings = self.cfg.features.normalize_embeddings
        self.dtype = dtype
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=self.dtype
        )
        self.model = self._load_model()
    
    def _load_model(self):
        login(token=os.getenv("HUGGINGFACE_TOKEN"))
        processor = AutoImageProcessor.from_pretrained(self.model_name)
        model = AutoModel.from_pretrained(
            self.model_name, 
            attn_implementation="sdpa",
            dtype = "auto",
            quantization_config = self.quantization_config
        )
        def wrapper(inputs:torch.Tensor):
            inputs = processor(inputs, return_tensors="pt").to(inputs.device)
            outputs = model(**inputs)
            out = outputs.last_hidden_state.mean(dim=1)
            return out
        return wrapper

    @torch.inference_mode()
    def forward(self, x:torch.Tensor):
        if self.resize_to is not None:
            x = F.interpolate(x, size=(self.resize_to, self.resize_to), mode='bilinear', align_corners=False)
            x = (x - self.mean) / self.std

        features = self.model(x)
        if self.normalize_embeddings:
            features = features / (features.norm(dim=-1, keepdim=True) + 1e-6) 

        return features