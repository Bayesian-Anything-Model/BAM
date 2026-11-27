import torch 
import torch.nn as nn
from src.v2.dinodisc.dinodisc import DinoDisc
from omegaconf import DictConfig

__DISCRIMINATOR_REGUSTRY__ = {}

def register_disc(name:str):
    def wrapper(cls):
        if name in __DISCRIMINATOR_REGUSTRY__:
            raise ValueError(f"Cannot register duplicate discriminator model: ({name})")
        else:
            __DISCRIMINATOR_REGUSTRY__[name]=cls
        return cls
    return wrapper

def get_discriminator(name, cfg, device, **kwargs):
    if name.lower() not in __DISCRIMINATOR_REGUSTRY__:
        raise ValueError(f"Discriminator model {name} not found in registry")
    model_cls = __DISCRIMINATOR_REGUSTRY__[name.lower()]
    return model_cls(cfg, device, **kwargs)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, batch_norm=True):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.batch_norm = batch_norm
        
        if self.in_channels!=self.out_channels:
            self.out_channels = self.in_channels
        
        self.input_conv = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=(1,1))
        self.layers = nn.Sequential(
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv2d(self.in_channels, self.out_channels, kernel_size=(3, 3), padding=1),
            # nn.BatchNorm2d(self.out_chans),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv2d(self.in_channels, self.out_channels, kernel_size=(3, 3), padding=1),
        )

    def forward(self, input1):
        output = input1
        return self.layers(output) + self.input_conv(output)

class FullDownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.downsample = nn.Sequential(
            nn.AvgPool2d(kernel_size=(2, 2), stride=2),
            nn.Conv2d(self.in_channels, self.out_channels, kernel_size=(3, 3), padding=1),
            nn.InstanceNorm2d(self.out_channels),
            nn.LeakyReLU(negative_slope=0.2),
        )

    def forward(self, input1):
        return self.downsample(input1)  

    def __repr__(self):
        return f'AvgPool(in_chans={self.in_channels}, out_chans={self.out_channels}\nResBlock(in_chans={self.out_channels}, out_chans={self.out_channels}'

# Conditional discriminator
@register_disc(name="cond_disc")
class DiscriminatorCond(nn.Module):
    def __init__(self, cfg:DictConfig, device: torch.device, **kwargs):
        """
        Args:
            in_chans (int): Number of channels in the input1 to the U-Net model.
            out_chans (int): Number of channels in the output to the U-Net model.
        """
        super().__init__()
        self.cfg = cfg
        self.in_channels = self.cfg.discriminator.in_channels*2 # because we will concatenate x and y
        self.out_channels = self.cfg.discriminator.out_channels
        self.im_size = self.cfg.discriminator.im_size

        num_layers = self.cfg.discriminator.num_layers

        # --- 
        self.initial_layers = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=(3, 3), padding=1),  # 384x384
            nn.LeakyReLU(negative_slope=0.2)
        )

        self.encoder_layers = nn.ModuleList()
        ch = 32
        for _ in range(num_layers//2+1 if num_layers%2==1 else num_layers//2):
            self.encoder_layers += [FullDownBlock(ch, 2*ch)]
            ch = 2*ch
        
        for _ in range(num_layers//2):
            self.encoder_layers += [FullDownBlock(ch, ch//2)]
            ch = ch//2

        self.dense_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ch * int(self.im_size/2**num_layers)**2, self.out_channels),
            nn.Sigmoid(),
        )

    def forward(self, input1:torch.Tensor, y:torch.Tensor)->torch.Tensor:
        assert input1.shape[-1]==y.shape[-1]==self.im_size, "Dimension should be the same."
        output = torch.cat([input1, y], dim=1)
        output = self.initial_layers(output)

        # Apply down-sampling layers
        for layer in self.encoder_layers:
            output = layer(output)
        return self.dense_layer(output)

# Patch based discriminator
@register_disc(name="patch_disc")
class Discriminator(nn.Module):
    r"""
    PatchGAN Discriminator.
    Rather than taking IMG_CHANNELSxIMG_HxIMG_W all the way to
    1 scalar value , we instead predict grid of values.
    Where each grid is prediction of how likely
    the discriminator thinks that the image patch corresponding
    to the grid cell is real
    """
    def __init__(self, cfg:DictConfig, device: torch.device, **kwargs):
        super().__init__()
        self.cfg = cfg
        self.out_channels = self.cfg.discriminator.out_channels
        self.im_channels = self.cfg.discriminator.im_channels
        activation = nn.LeakyReLU(0.2)
        layers_dim = [self.im_channels] + self.cfg.discriminator.conv_channels + [self.out_channels]
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(layers_dim[i], layers_dim[i + 1],
                          kernel_size=self.cfg.discriminator.kernels[i],
                          stride=self.cfg.discriminator.strides[i],
                          padding=self.cfg.discriminator.paddings[i],
                          bias=False if i !=0 else True),
                nn.BatchNorm2d(layers_dim[i + 1]) if i != len(layers_dim) - 2 and i != 0 else nn.Identity(),
                activation if i != len(layers_dim) - 2 else nn.Identity()
            )
            for i in range(len(layers_dim) - 1)
        ])
    
    def forward(self, input1:torch.Tensor, y:torch.Tensor=None)->torch.Tensor:
        if y is not None:
            input1 = torch.cat([input1, y], dim=1)
        out = input1
        for layer in self.layers:
            out = layer(out)
        return out

@register_disc(name="dino_disc")
class DinoDiscriminator(DinoDisc):
    """Thin wrapper aligning with legacy API expecting (fake, real) outputs."""

    def __init__(self, cfg:DictConfig, device: torch.device, **kwargs):
        super().__init__(cfg = cfg, device=device, **kwargs)

    def classify(self, img: torch.Tensor) -> torch.Tensor:
        return super().forward(img)

    def forward(self, input1: torch.Tensor, input2: torch.Tensor | None = None):
        logits_input1 = self.classify(input1)
        if input2 is not None:
            logits_input2 = self.classify(input2)
            return logits_input1, logits_input2
        else:
            return logits_input1