import os
import glob
import random
import argparse

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def by(acc):
    """Format an accuracy value with ANSI colour (green ≥ 0.80, yellow ≥ 0.70, else red)."""
    if acc >= 0.80:
        return f'\033[0;32m{acc:.3f}\033[0m'
    elif acc >= 0.70:
        return f'\033[0;33m{acc:.3f}\033[0m'
    else:
        return f'\033[0;31m{acc:.3f}\033[0m'


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Gradient utilities
# ---------------------------------------------------------------------------

def detect_grad_nan(model):
    for name, param in model.named_parameters():
        if param.grad is not None and torch.isnan(param.grad).any():
            print(f'[warn] NaN gradient detected in {name}')


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------

def compute_accuracy(logits, label):
    pred = torch.argmax(logits, dim=1)
    return (pred == label).float().mean().item()


# ---------------------------------------------------------------------------
# Checkpoint utilities
# ---------------------------------------------------------------------------

def get_resume_file(checkpoint_dir):
    """Return the path to the highest-numbered epoch checkpoint in checkpoint_dir."""
    filelist = glob.glob(os.path.join(checkpoint_dir, '*.pth'))
    filelist = [x for x in filelist if os.path.basename(x) != 'max_acc.pth']
    if not filelist:
        return None
    epochs = []
    valid = []
    for x in filelist:
        stem = os.path.splitext(os.path.basename(x))[0]
        if stem.isdigit():
            epochs.append(int(stem))
            valid.append(x)
    if not valid:
        return None
    return valid[int(np.argmax(epochs))]


def load_model(model, path):
    """
    Load a saved checkpoint into *model*.

    Handles the DataParallel 'module.' prefix automatically:
      - ckpt has module. + model has module.  → direct load (both DataParallel)
      - ckpt has module. + model has no module. → strip prefix  (plain model)
      - ckpt no module.  + model has module.  → add prefix    (wrap into DP)
      - neither has module.                    → direct load
    """
    state = torch.load(path, map_location='cpu')
    state_dict = state['params'] if 'params' in state else state

    ckpt_has_module  = any(k.startswith('module.') for k in state_dict)
    model_has_module = any(k.startswith('module.') for k in model.state_dict())

    if ckpt_has_module and not model_has_module:
        # Checkpoint from DataParallel, loading into plain model
        state_dict = {k[len('module.'):]: v for k, v in state_dict.items()}
    elif not ckpt_has_module and model_has_module:
        # Checkpoint from plain model, loading into DataParallel model
        state_dict = {'module.' + k: v for k, v in state_dict.items()}
    # else: prefixes already match → load as-is

    model_state = model.state_dict()
    filtered = {k: v for k, v in state_dict.items() if k in model_state}
    missing  = set(model_state.keys()) - set(filtered.keys())
    extra    = set(state_dict.keys())  - set(model_state.keys())
    if missing:
        print(f'[warn] load_model: {len(missing)} model keys absent from checkpoint '
              f'(e.g. "{next(iter(missing))}")')
    if extra:
        print(f'[warn] load_model: {len(extra)} checkpoint keys not in model '
              f'(e.g. "{next(iter(extra))}")')
    model.load_state_dict(filtered, strict=False)
    return model


# ---------------------------------------------------------------------------
# Number of training classes per dataset
# ---------------------------------------------------------------------------

_NUM_CLASS = {
    'cub':    100,
    'mini':    64,
    'tiered': 351,
    'fc100':   60,
}


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def setup_run(arg_mode='train'):
    parser = argparse.ArgumentParser(description='MFSIN few-shot image classification')

    # ---- Dataset ----
    parser.add_argument('-dataset', '--dataset', type=str, default='cub',
                        choices=['cub', 'mini', 'tiered', 'fc100'])
    parser.add_argument('-data_dir', '--data_dir', type=str, default='../data',
                        help='Root directory that contains the dataset folders')

    # ---- Few-shot protocol ----
    parser.add_argument('-way',   '--way',   type=int, default=5)
    parser.add_argument('-shot',  '--shot',  type=int, default=1)
    parser.add_argument('-query', '--query', type=int, default=15)

    # ---- Training hyper-parameters ----
    # Paper Sec 4.2: 80 epochs total, LR reduced ×0.1 every 10 epochs after epoch 60
    #   → milestones = [60, 70], gamma = 0.1
    parser.add_argument('-batch',      '--batch',      type=int,   default=64)
    parser.add_argument('-max_epoch',  '--max_epoch',  type=int,   default=80)
    parser.add_argument('-lr',         '--lr',         type=float, default=0.1)
    parser.add_argument('-milestones', '--milestones', nargs='+',  type=int,
                        default=[60, 70])
    parser.add_argument('-gamma',      '--gamma',      type=float, default=0.1)
    parser.add_argument('-seed',       '--seed',       type=int,   default=1)
    parser.add_argument('-start_epoch','--start_epoch',type=int,   default=1)
    parser.add_argument('-save_freq',  '--save_freq',  type=int,   default=10)
    parser.add_argument('--resume', '-resume', action='store_true', default=False)

    # ---- Model hyper-parameters ----
    parser.add_argument('-temperature',      '--temperature',      type=float, default=0.2)
    parser.add_argument('-temperature_attn', '--temperature_attn', type=float, default=2.0)
    parser.add_argument('-lamb',             '--lamb',             type=float, default=1.5)
    parser.add_argument('-num_token',        '--num_token',        type=int,   default=4)

    # ---- Episode counts ----
    parser.add_argument('-val_episode',  '--val_episode',  type=int, default=200)
    parser.add_argument('-test_episode', '--test_episode', type=int, default=2000)

    # ---- GPU ----
    parser.add_argument('-gpu', '--gpu', type=str, default='0',
                        help='Comma-separated GPU IDs, e.g. "0" or "0,1"')

    # ---- Logging / saving ----
    parser.add_argument('-extra_dir', '--extra_dir', type=str, default='run',
                        help='Sub-directory appended to the checkpoint path')
    parser.add_argument('--no_wandb', '-no_wandb', action='store_true', default=False)
    parser.add_argument('-wandb_proj', '--wandb_proj', type=str, default='mfsin')

    args = parser.parse_args()

    # ---- Derived fields ----
    gpu_ids = args.gpu.split(',')
    # Map user-specified GPU IDs to zero-indexed visible devices
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    args.device_ids = list(range(len(gpu_ids)))

    args.num_class = _NUM_CLASS[args.dataset]

    # Build save path
    shot_tag = f'{args.shot}shot'
    args.save_path = os.path.join(
        'checkpoints', f'{args.dataset}_{shot_tag}', args.extra_dir)
    os.makedirs(args.save_path, exist_ok=True)

    # Initialise wandb (only for train mode to avoid double-init)
    if not args.no_wandb and arg_mode == 'train':
        try:
            import wandb
            wandb.init(project=args.wandb_proj, config=vars(args))
        except ImportError:
            print('[warn] wandb not installed – skipping.')
            args.no_wandb = True

    _print_args(args)
    return args


def _print_args(args):
    print('\n' + '=' * 60)
    print(f'  Dataset : {args.dataset}  |  {args.way}-way {args.shot}-shot')
    print(f'  GPU     : {args.gpu}  |  device_ids={args.device_ids}')
    print(f'  Save to : {args.save_path}')
    print('=' * 60 + '\n')
