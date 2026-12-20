import torch
import numpy as np
import random
import os
import argparse
from loader.sampler import LabelSampler
from loader.data_loader import load_data_for_test, load_data_for_MultiDA
from model.model import MODEL_Enhanced
from utils.optimizer import get_optimizer
from utils.train_UDA import train_for_UDA_enhanced
from utils import globalvar as gl
from utils.logger import setup_logger, setup_tensorboard

def str_to_bool(value):
    if isinstance(value, bool):
        return value
    value = value.strip().lower()
    if value in ('true', '1', 'yes', 'y', 'on'):
        return True
    if value in ('false', '0', 'no', 'n', 'off'):
        return False
    raise argparse.ArgumentTypeError('Expected a boolean value')

# Configure the experiment and optional loss components.
parser = argparse.ArgumentParser()
parser.add_argument('--root_dir', type=str, default='./data',
                    help='root dir of the dataset')
parser.add_argument('--dataset', type=str, default='office_home',
                    help='the name of dataset')
parser.add_argument('--source', type=str, nargs='+', default=['Art', 'Clipart', 'Product'],
                    help='source domain')
parser.add_argument('--target', type=str, default='Real_World',
                    help='target domain')
parser.add_argument('--net', type=str, default='resnet',
                    choices=['resnet18', 'resnet'],
                    help='which network to use')
parser.add_argument('--gpu', type=int, default=0,
                    help='gpu')
parser.add_argument('--lr', type=float, default=0.005,
                    help='learning rate (default: 0.01)')
parser.add_argument('--lr_mult', type=float, nargs=4, default=[0.1, 0.1, 1, 1],
                    help='lr_mult (default: [0.1, 0.1, 1, 1])')
parser.add_argument('--epochs', type=int, default=200,
                    help='number of epochs to train (default: 200)')
parser.add_argument('--steps', type=int, default=50000,
                    help='number of steps to train (default: 50000)')
parser.add_argument('--save_steps', type=int, default=1000,
                    help='number of steps to record and save model (default: 1000)')
parser.add_argument('--update_steps', type=int, default=1000,
                    help='number of steps to update pseudo labels (default: 2000)')
parser.add_argument('--start_train', type=int, default=2000,
                    help='number of steps to start train (default: 2000)')
parser.add_argument('--lambd_step', type=int, default=25000,
                    help='number of steps to cal lambd (the training progress linearly changing from 0 to 1)')
parser.add_argument('--num_class', type=int, default=7,
                    help='number of class')
parser.add_argument('--save_check', type=bool, default=True,
                    help='save checkpoint or not(default: True)')
parser.add_argument('--patience', type=int, default=10,
                    help='early stopping to wait for improvment before terminating. (default: 10)')
parser.add_argument('--early', type=bool, default=True,
                    help='early stopping or not(default: True)')
parser.add_argument('--momentum', type=float, default=0.9,
                    help='MOMENTUM of SGD (default: 0.9)')
parser.add_argument('--decay', type=float, default=0.0005,
                    help='DECAY of SGD (default: 0.0005)')
parser.add_argument("--batch_size", default=16, type=int, help="batch size")
parser.add_argument('--seed', type=int, default=0,
                    help='seed')

parser.add_argument('--z_dim', type=int, default=512,
                    help='dimension of hypernetwork latent space (default: 512)')
parser.add_argument('--use_edl', type=str_to_bool, default=True,
                    help='use Evidential Deep Learning loss (default: True)')

parser.add_argument('--use_mi', type=str_to_bool, default=True,
                    help='use Mutual Information loss for domain alignment (default: True). ')

args = parser.parse_args()

DEVICE = torch.device('cuda:' + str(args.gpu) if torch.cuda.is_available() else 'cpu')
gl._init()
gl.set_value('DEVICE', DEVICE)
bottleneck_dim = 1024

# Set random seeds and deterministic cuDNN options.
seed = args.seed
torch.manual_seed(seed)
random.seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if __name__ == '__main__':

    os.makedirs('./logs', exist_ok=True)
    os.makedirs('./runs', exist_ok=True)
    os.makedirs('./save', exist_ok=True)

    logger = setup_logger(args)
    writer = setup_tensorboard(args)

    try:
        logger.info("=" * 80)
        logger.info("ENHANCED MODEL EXPERIMENT")
        logger.info("=" * 80)
        logger.info("EXPERIMENT CONFIGURATION")
        logger.info("-" * 80)
        for key, value in vars(args).items():
            logger.info(f"{key}: {value}")
        logger.info("-" * 80)

        logger.info("SYSTEM INFORMATION")
        logger.info("-" * 80)
        logger.info(f"PyTorch version: {torch.__version__}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logger.info(f"CUDA device: {torch.cuda.get_device_name(args.gpu)}")
        logger.info("=" * 80)

        if hasattr(logger, 'handlers'):
            for handler in logger.handlers:
                handler.flush()

        gl.set_value('logger', logger)
        gl.set_value('writer', writer)

        # Prepare source and target data loaders for pretraining.
        dataloaders = {}
        select_class_num = args.batch_size // 2
        while select_class_num > args.num_class:
            select_class_num //= 2
        label_sampler = LabelSampler(args.start_train, args.num_class, select_class_num)

        logger.info("LOADING DATASETS")
        logger.info("-" * 80)

        dataloaders['src_train'], dataloaders['tar_train'] = load_data_for_MultiDA(
            args, args.root_dir, args.dataset, args.source, args.target,
            args.batch_size, label_sampler, pretrain=True
        )

        for idx, ele in enumerate(dataloaders['src_train']):
            logger.info(f"Source domain {idx + 1} dataset size: {len(ele.dataset)}")
        logger.info(f"Target domain dataset size: {len(dataloaders['tar_train'].dataset)}")

        dataloaders['tar_test'] = load_data_for_test(
            args, args.root_dir, args.dataset, args.source, args.target, args.batch_size
        )

        logger.info(f"Test dataset size: {len(dataloaders['tar_test'].dataset)}")
        logger.info("=" * 80)

        logger.info("INITIALIZING ENHANCED MODEL")
        logger.info("-" * 80)
        logger.info(f"Model architecture: {args.net}")
        logger.info(f"Bottleneck dimension: {bottleneck_dim}")
        logger.info(f"HyperNetwork z_dim: {args.z_dim}")
        logger.info(f"Using EDL: {args.use_edl}")

        logger.info(f"Using MI: {args.use_mi}")
        if args.use_mi:
            logger.info(f"MI weight: 0.5")

        logger.info(f"Learning rate: {args.lr}")

        # Initialize the model and optimizer before training.
        model = MODEL_Enhanced(
            args.net,
            args.num_class,
            bottleneck_dim,
            z_dim=args.z_dim,
            use_edl=args.use_edl,
            use_mi=args.use_mi
        ).to(DEVICE)

        optimizer = get_optimizer(model, args.lr, args.lr_mult, args.momentum, args.decay)
        logger.info("=" * 80)

        if hasattr(logger, 'handlers'):
            for handler in logger.handlers:
                handler.flush()

        train_for_UDA_enhanced(args, model, optimizer, dataloaders)

    except Exception as e:

        logger.error(f": {e}", exc_info=True)

        if hasattr(logger, 'handlers'):
            for handler in logger.handlers:
                handler.flush()

        raise
