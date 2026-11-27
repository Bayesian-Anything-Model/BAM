import torch 
import torch.nn as nn
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from src.v2.utils.utils import set_seed
from src.v2.datasets.datasets import get_dataloader, get_datasets
from src.v2.physics.forward_models import get_physics_model
from src.v2.tools.trainer_CMs_general import Trainer
from src.v2.models.models import Models
from src.v2.physics.stacked_sbm_physics import StackedJointPhysics
from src.v2.scheduler.scheduler import SIScheduler

from src.v2.utils.callbacks import SaveLoadModel, EMACallbackModule, TrainingLogger
from src.v2.utils.distributed_system import DistributedSystem, is_main_process

import hydra
import logging
import torch.distributed as dist
from huggingface_hub import login

from model_ram.ram.ram.models.ram import RAM as MyRAM
import ram as r

from omegaconf import OmegaConf, DictConfig
from glob import glob
from dotenv import load_dotenv
import datetime
import os
load_dotenv()


def _as_plain_list(value):
    """Convert OmegaConf/list/tuple/scalar config entries to a Python list."""
    if value is None:
        return []
    if isinstance(value, (str, int, float)):
        return [value]
    try:
        return list(value)
    except TypeError:
        return [value]


def _node_has_name(node) -> bool:
    return OmegaConf.select(node, "name", default=None) is not None


def ensure_problem_configs(cfg):
    """
    Make the config compatible with both styles:

      fixed style:
          cfg.problems.name = "deblurring"

      general style:
          cfg.problems.deb.name = "deblurring"
          cfg.problems.sr.name  = "super_resolution_bicubic"
          ...

    Physics constructors in src/v2/physics/forward_models.py expect
    cfg.problems to be the *active leaf* problem config.  Therefore, in the
    general style, we first preserve the full problem bank under
    cfg.problem_configs, and later overwrite cfg.problems with one selected
    leaf before constructing dphys.
    """
    OmegaConf.set_struct(cfg, False)

    if OmegaConf.select(cfg, "problem_configs", default=None) is not None:
        return

    problems = OmegaConf.select(cfg, "problems", default=None)
    if problems is None:
        return

    # Already fixed/single-problem style: nothing to preserve.
    if _node_has_name(problems):
        return

    # General bank style: at least one child has a `name` field.
    has_problem_children = False
    try:
        keys = list(problems.keys())
    except Exception:
        keys = []

    for key in keys:
        try:
            if _node_has_name(problems[key]):
                has_problem_children = True
                break
        except Exception:
            continue

    if has_problem_children:
        bank = OmegaConf.create(OmegaConf.to_container(problems, resolve=False))
        OmegaConf.update(cfg, "problem_configs", bank, force_add=True)


def _find_problem_config_in_bank(bank, phys_name: str):
    if bank is None:
        return None

    phys_name = str(phys_name)

    # Direct key match first, useful if list_problems contains keys like deb/sr.
    if OmegaConf.select(bank, phys_name, default=None) is not None:
        return OmegaConf.select(bank, phys_name)

    try:
        keys = list(bank.keys())
    except Exception:
        keys = []

    # Match by the nested registered physics name, e.g. deb.name == deblurring.
    for key in keys:
        node = bank[key]
        node_name = OmegaConf.select(node, "name", default=None)
        if str(node_name) == phys_name:
            return node

    return None


def activate_problem_config(cfg, phys_name: str) -> str:
    """
    Rewrite cfg.problems to the selected single-problem config and return the
    registered physics name.  This is the compatibility layer needed because
    the physics classes read fields directly from cfg.problems.*.
    """
    OmegaConf.set_struct(cfg, False)
    ensure_problem_configs(cfg)

    current_name = OmegaConf.select(cfg, "problems.name", default=None)
    bank = OmegaConf.select(cfg, "problem_configs", default=None)

    if bank is None:
        if current_name is None:
            raise ValueError("Fixed-problem config must define cfg.problems.name.")
        return str(current_name)

    selected = _find_problem_config_in_bank(bank, phys_name)
    if selected is None:
        available = []
        try:
            for key in bank.keys():
                node_name = OmegaConf.select(bank[key], "name", default=None)
                available.append(f"{key}:{node_name}")
        except Exception:
            pass
        raise ValueError(
            f"Could not find problem config for {phys_name!r} in cfg.problem_configs. "
            f"Available entries: {available}"
        )

    selected_copy = OmegaConf.create(OmegaConf.to_container(selected, resolve=False))
    if OmegaConf.select(selected_copy, "name", default=None) is None:
        OmegaConf.update(selected_copy, "name", str(phys_name), force_add=True)

    OmegaConf.update(cfg, "problems", selected_copy, force_add=True)
    return str(OmegaConf.select(cfg, "problems.name"))


def get_configured_problem_names(cfg):
    """
    Supports both config styles:
      1. fixed problem: cfg.problems.name = "deblurring";
      2. general problem bank: cfg.problem_configs.{deb,sr,inp,demosaic}.name
         or cfg.problems.{deb,sr,inp,demosaic}.name.
    """
    ensure_problem_configs(cfg)

    list_problems = OmegaConf.select(cfg, "list_problems", default=None)
    if list_problems is not None:
        names = [str(x) for x in _as_plain_list(list_problems)]
        if len(names) > 0:
            return names

    bank = OmegaConf.select(cfg, "problem_configs", default=None)
    if bank is not None:
        names = []
        for key in bank.keys():
            node_name = OmegaConf.select(bank[key], "name", default=None)
            names.append(str(node_name) if node_name is not None else str(key))
        if len(names) > 0:
            return names

    fixed_name = OmegaConf.select(cfg, "problems.name", default=None)
    if fixed_name is not None:
        return [str(fixed_name)]

    raise ValueError(
        "Could not infer any physics problem from the config. Expected either "
        "cfg.problems.name, cfg.list_problems, or a general problem bank under "
        "cfg.problems / cfg.problem_configs."
    )


def get_problem_tag(cfg):
    names = get_configured_problem_names(cfg)
    return names[0] if len(names) == 1 else "general"


@hydra.main(version_base=None, config_path="configs/v2", config_name="config")
def main(cfg):
    # set seed for reproductivity
    seed = cfg.setup.seed
    # set_seed(seed)

    # Compatibility with both fixed-problem configs and general_config.
    # In general_config mode, preserve the full bank in cfg.problem_configs,
    # then make cfg.problems a valid active leaf before any module sees it.
    OmegaConf.set_struct(cfg, False)
    configured_problem_names = get_configured_problem_names(cfg)
    if len(configured_problem_names) > 1:
        initial_problem_name = str(OmegaConf.select(cfg, "eval_problem", default=configured_problem_names[0]))
    else:
        initial_problem_name = configured_problem_names[0]
    initial_problem_name = activate_problem_config(cfg, initial_problem_name)

    run_date = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # set root path for saving logs and checkpoints
    root = "./"
    if "debug" in cfg.status.lower() or cfg.data.number_sample_per_epoch<1000:
        root = os.path.join(root, f"debug_consistency_flow/lagrangian_{cfg.data.number_sample_per_epoch}_s", run_date)
    cfg.setup.root = root
    cfg.setup.save_date = run_date

    # distributed setup
    dist_sys = DistributedSystem()
    dist_sys.setup_distributed()
    dist_params = dist_sys.get_setup()
    device = dist_params["device"]
    rank = dist_params["rank"]
    world_size = dist_params["world_size"]
    local_rank = dist_params["local_rank"]
    cfg.setup.rank = rank
    cfg.setup.local_rank = local_rank
    cfg.setup.world_size = world_size
    cfg.setup.distributed = dist_params["is_distributed"] and world_size > 1

    if is_main_process():
        print(f"Distributed setup: {dist_params}", flush=True)

    hf_token = os.getenv("HUGGINGFACE_TOKEN")
    if hf_token and is_main_process():
        login(token=hf_token)
    if cfg.setup.distributed:
        dist.barrier()

    # training goes here
    if "lagrangian" in cfg.train.get("consistency_loss", "").lower():
        cfg.setup.version= "cm_lagrangian"
    elif "tangent" in cfg.train.get("consistency_loss", "").lower():
        cfg.setup.version= "cm_tangent"
    elif "discrete" in cfg.train.get("consistency_loss", "").lower():
        cfg.setup.version= "cm_discrete"
    else:
        cfg.setup.version= "cm_no_consistency"

    log_path = os.path.join(cfg.setup.root, "results_CM_News", cfg.setup.version, "logs", "train")
    traininglogger = TrainingLogger(log_interval=cfg.logs.log_interval, used_wandb=cfg.logs.used_wandb, save_path=log_path, log_name="DCM_bam_log_training")

    # monitor logs with wandb 
    run_date = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if cfg.logs.used_wandb:
        if is_main_process():
            import wandb
            problem_tag = get_problem_tag(cfg)
            kernel_name = ""
            if problem_tag == "deblurring":
                kernel = OmegaConf.select(cfg, "problems.kernel_name", default=None)
                if kernel is not None:
                    kernel_name = f"_{kernel}_"
            wandb.login(key=os.getenv("WANDB_API_KEY"))
            wandb.init(
                # entity="RANDOM_CM",
                project=cfg.logs.wandb_project_name,
                name=f"SI_LSD_CM-BAM_{problem_tag}{kernel_name}_{cfg.setup.name_dataset}_{str(run_date)}",
            )
        else:
            os.environ["WANDB_MODE"] = "disabled"
            

    # satasets and dataloaders
    testset = get_datasets(cfg, subset_data="test")
    trainset = get_datasets(cfg, subset_data="train")   
    if cfg.setup.distributed:
        train_sampler = None if cfg.data.is_random_sampler else DistributedSampler(
            trainset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )
        test_sampler = DistributedSampler(
            testset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        )
    else:
        train_sampler = None
        test_sampler = None
    trainloader = get_dataloader(dataset=trainset, cfg=cfg, subset_data="train", sampler_distributed=train_sampler)
    testloader = get_dataloader(dataset=testset, cfg=cfg, subset_data="test", sampler_distributed=test_sampler)

    # physics and stacked physics models.
    # For a general_config problem group, the trainer will resample/rebuild the
    # physics every training batch.  We still initialize the model with the first
    # configured problem so that Models has valid dphys/stacked_dphys references.
    problem_names = configured_problem_names
    if len(problem_names) > 1 and is_main_process():
        print(f"[config] general problem training enabled with problems={problem_names}; initial_problem={initial_problem_name}")
    elif is_main_process():
        print(f"[config] fixed problem training with problem={initial_problem_name}")

    # cfg.problems has already been rewritten to the selected active leaf.
    dphys = get_physics_model(name=initial_problem_name, cfg=cfg, device=device)
    stacked_dphys = StackedJointPhysics(physics=dphys, device=device, cfg=cfg)

    # stochastic-interpolant scheduler, model and trainer
    si_scheduler = SIScheduler(cfg=cfg, device=device)
    ram = MyRAM(device=device, cfg=cfg).to(device)
    model = Models(dphys=dphys,stacked_dphys=stacked_dphys, scheduler=si_scheduler, device=device, cfg=cfg, ram =ram)
    model = model.to(device = device)

    # Calback for saving and loading model, and exponential moving average (EMA) of the model parameters
    load_save_model=SaveLoadModel(device=device, cfg=cfg)
    ema_model = EMACallbackModule(model=model, ema_decay=cfg.model.ema_decay)

    # trainer
    trainer =  Trainer(
        model=model,
        si_scheduler=si_scheduler,
        dphys=dphys, 
        trainloader=trainloader, 
        testloader=testloader, 
        device=device, 
        cfg=cfg, 
        ema_model=ema_model,
        traininglogger=traininglogger,
        load_save_model=load_save_model,
        model_pretrained=None
    )

    # code save
    import shutil
    now = datetime.datetime.now()
    date_str = now.strftime("%Y-%m-%d")     
    time_str = now.strftime("%H-%M-%S") 
    if cfg.setup.save_code and is_main_process():
        name_folder = "BAM_backups" if "debug" not in cfg.setup.root else "BAM_debug_backups"
        run_dir = os.path.join(cfg.setup.root, name_folder, f"{str(date_str)}_{time_str}")
        code_dir = run_dir
        sub_path_name = "v2"
        subfolders = [f"./src/{sub_path_name}/models", 
                      f"./src/{sub_path_name}/tools", 
                      f"./src/{sub_path_name}/datasets", 
                      f"./src/{sub_path_name}/physics", 
                      f"./src/{sub_path_name}/utils", 
                      f"./src/{sub_path_name}/scheduler", 
                      f"./src/{sub_path_name}/dinodisc"
                    ] 
        
        for path in subfolders:
            os.makedirs(os.path.dirname(path.replace("./", code_dir + os.path.sep)), exist_ok=True)
            if os.path.isdir(path):
                shutil.copytree(path, path.replace("./", code_dir + os.path.sep))
            else:
                shutil.copy(path, path.replace("./", code_dir + os.path.sep))
        # save the config file
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        with open(os.path.join(run_dir, 'training_options.json'), 'wt') as f:
            import json
            json.dump(cfg_dict, f, indent=2, ensure_ascii=True)
        OmegaConf.save(config=cfg, f=os.path.join(run_dir, "training_options.yaml"))
    if cfg.setup.distributed:
        dist.barrier()
    
    #
    if is_main_process():
        print("All processes are synchronized. Start training now!", flush=True)
    trainer.train(cfg.train.epochs)

if __name__ == "__main__":
    main()
