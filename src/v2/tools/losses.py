import torch 
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd

from abc import ABC
import numpy as np

class BaseLosses(ABC):
    def __init__(self, cfg, discriminator, **kwargs):
        self.cfg = cfg
        self.discriminator = discriminator
        self.adversarial_loss = nn.BCEWithLogitsLoss()

    def compute_gradient_penalty(self, real:torch.Tensor, fake:torch.Tensor, y:torch.Tensor)->torch.Tensor:
        """Calculates the gradient penalty loss for WGAN GP"""
        Tensor = torch.FloatTensor
        # Random weight term for interpolation between real and fake samples
        alpha = Tensor(np.random.random((real.size(0), 1, 1, 1))).to(real.device)
        # Get random interpolation between real and fake samples
        interpolates = (alpha * real + ((1 - alpha) * fake)).requires_grad_(True)
        if "cond" not in self.cfg.discriminator.name:
            d_interpolates = self.discriminator(input1=interpolates)
        else:
            d_interpolates = self.discriminator(input1=interpolates, y=y)
        real = Tensor(d_interpolates.shape).fill_(1.0).to(real.device)

        # Get gradient w.r.t. interpolates
        gradients = autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=real,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]

        gradients = gradients.view(gradients.size(0), -1)
        # gradient_penalty = torch.sqrt(torch.sum(gradients ** 2, dim=1) + 1e-12)
        gradient_penalty = ((1 - gradients.norm(2, dim=1)) ** 2).mean() 
        return gradient_penalty
    
    def gradient_penalty(self, fake:torch.Tensor, real:torch.Tensor, y:torch.Tensor):
        gradient_penalty = self.compute_gradient_penalty(real.detach(), fake.detach(), y.detach())
        return self.cfg.train.gp_weight * gradient_penalty
    
    
    def discriminator_loss(self, real:torch.Tensor, fake:torch.Tensor, y_up:torch.Tensor, real_label:torch.Tensor, fake_label:torch.Tensor, *args, **kwargs ):
        raise NotImplementedError("Adversarial loss function not implemented.")

    def generator_loss(self, fake:torch.Tensor, y:torch.Tensor, real_label:torch.Tensor):
        raise NotImplementedError("Generator loss function not implemented.")

__LOSSES_REGISTRY__ = {}

def register_losses(name):
    def register_losses_cls(cls):
        if name in __LOSSES_REGISTRY__:
            raise ValueError(f"Cannot register duplicate losses ({name})")
        __LOSSES_REGISTRY__[name] = cls
        return cls
    return register_losses_cls

def get_losses(name, cfg, discriminator, **kwargs)->BaseLosses:
    if name not in __LOSSES_REGISTRY__:
        raise ValueError(f"Losses ({name}) not found in registry")
    return __LOSSES_REGISTRY__[name](cfg, discriminator, **kwargs)
    
# discriminator loss 
@register_losses(name = "patch_disc")
class losses_pathc_discriminator(BaseLosses):
    def __init__(self, cfg, discriminator, **kwargs):
        super().__init__(cfg, discriminator, **kwargs)
        self.discriminator = discriminator

    def softplus_d_loss(self, fake_logits:torch.Tensor, real_logits:torch.Tensor)->torch.Tensor:
        l_real = F.softplus(-real_logits)
        l_fake = F.softplus(fake_logits)
        return (l_real + l_fake).mean()

    def hinge_d_loss(self, real:torch.Tensor, fake:torch.Tensor)->torch.Tensor:
        real_logits = self.discriminator(input1=real)
        fake_logits = self.discriminator(input1=fake)
        loss_real = F.relu(1.0 - real_logits).mean()
        loss_fake = F.relu(1.0 + fake_logits).mean()
        return loss_real + loss_fake

    def hinge_g_loss(self, fake:torch.Tensor)->torch.Tensor:
        fake_logits = self.discriminator(input1=fake)
        return -fake_logits.mean()

    # CRAM loss
    def softplus_g_loss(self, fake:torch.Tensor)->torch.Tensor:
        fake_logits = self.discriminator(input1=fake)
        return F.softplus(-fake_logits).mean()
    
    def generator_loss(self, fake:torch.Tensor, *args, **kwargs)->torch.Tensor:
        return self.softplus_g_loss(fake)
    
    def discriminator_loss(
            self, 
            real:torch.Tensor, 
            fake:torch.Tensor, 
            y:torch.Tensor, 
            real_label:torch.Tensor, 
            fake_label:torch.Tensor, 
            *args, 
            **kwargs 
        )->torch.Tensor:
        real_logits = self.discriminator(input1=real)
        fake_logits = self.discriminator(input1=fake)
        d_loss = self.softplus_d_loss(fake_logits, real_logits)
        return d_loss
    

@register_losses(name = "cond_disc")
class losses_cond_discriminator(BaseLosses):
    def __init__(self, cfg, dicriminator, **kwargs):
        super().__init__(cfg, dicriminator, **kwargs)
        self.discriminator = dicriminator
        self.cfg=cfg
    
    ## ====> Adversarial loss function: Diffusion model
    def adversarial_loss_diffusion(self, y:torch.Tensor, fake:torch.Tensor, epoch:int)->torch.Tensor:
        out = self.discriminator(input1=fake, y=y)
        adv_weight = 1e-5
        if epoch <= 4:
            adv_weight = 1e-2
        elif epoch <= 22:
            adv_weight = 1e-4
        return adv_weight * out.mean()
    
    def generator_loss(self, fake:torch.Tensor, y:torch.Tensor, real_label:torch.Tensor)->torch.Tensor:
        fake_label = self.discriminator(input1=fake, y=y)
        g_loss = self.adversarial_loss(fake_label, real_label)
        # g_loss= - torch.mean(fake_label)
        return g_loss

    def discriminator_loss(
            self, 
            real:torch.Tensor, 
            fake:torch.Tensor, 
            y:torch.Tensor, 
            real_label:torch.Tensor, 
            fake_label:torch.Tensor, 
            *args, 
            **kwargs 
        )->torch.Tensor:
        real_logit = self.discriminator(input1=real, y=y)
        fake_logit = self.discriminator(input1=fake, y=y)
        d_loss = self.adversarial_loss(real_logit, real_label).mean()/2    
        d_loss += self.adversarial_loss(fake_logit, fake_label).mean()/2 

        # d_loss = -torch.mean(real_logit) + torch.mean(fake_logit)

        return d_loss


@register_losses(name = "dino_disc")
class losses_dino_discriminator(BaseLosses):
    def __init__(self, cfg, dicriminator, **kwargs):
        super().__init__(cfg, dicriminator, **kwargs)
        self.discriminator = dicriminator
        self.cfg=cfg
        if self.cfg.discriminator.reduction == "mean":
            self.reduce = torch.mean
        elif self.cfg.discriminator.reduction == "sum":
            self.reduce = torch.sum
        else:
            raise ValueError(f"Unsupported reduction '{self.cfg.discriminator.reduction}'")
    
    # ====> Adversarial loss function: Diffusion model
    def adversarial_loss_diffusion(self, y:torch.Tensor, fake:torch.Tensor, epoch:int)->torch.Tensor:
        out = self.discriminator(input1=fake)
        adv_weight = 1e-5
        if epoch <= 4:
            adv_weight = 1e-2
        elif epoch <= 22:
            adv_weight = 1e-4
        return adv_weight * out.mean()
    
    def softplus_d_loss(self, fake_logits:torch.Tensor, real_logits:torch.Tensor)->torch.Tensor:
        l_real = self.reduce(F.softplus(-real_logits))
        l_fake = self.reduce(F.softplus(fake_logits))
        return (l_real + l_fake)*0.5

    def hinge_d_loss(self, real_logits:torch.Tensor, fake_logits:torch.Tensor)->torch.Tensor:
        loss_real = self.reduce(F.relu(1.0 - real_logits))
        loss_fake = self.reduce(F.relu(1.0 + fake_logits))
        return (loss_real + loss_fake)*0.5

    def hinge_g_loss(self, fake:torch.Tensor)->torch.Tensor:
        fake_logits = self.discriminator(input1=fake)
        return self.reduce(-fake_logits)

    # CRAM loss
    def softplus_g_loss(self, fake:torch.Tensor)->torch.Tensor:
        fake_logits = self.discriminator(input1=fake)
        return self.reduce(F.softplus(-fake_logits))
    
    def generator_loss(self, fake:torch.Tensor, *args, **kwargs)->torch.Tensor:
        return self.softplus_g_loss(fake)
    
    def discriminator_loss(
            self, 
            real:torch.Tensor, 
            fake:torch.Tensor, 
            y:torch.Tensor, 
            real_label:torch.Tensor, 
            fake_label:torch.Tensor, 
            *args, 
            **kwargs 
        )->torch.Tensor:
        real_logits, fake_logits = self.discriminator(input1=real, input2=fake)
        if "softplus" in self.cfg.discriminator.loss_name:
            d_loss = self.softplus_d_loss(fake_logits, real_logits)
        elif "hinge" in self.cfg.discriminator.loss_name:
            d_loss = self.hinge_d_loss(real_logits, fake_logits)
        return d_loss

    


    

