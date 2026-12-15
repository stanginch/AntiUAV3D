import argparse
import datetime
import os
import sys
import warnings

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from tensorboardX import SummaryWriter

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.insert(0, ROOT_DIR)

from lib.helpers.dataloader_helper import build_dataloader
from lib.helpers.tester_helper import Evaluator
from lib.helpers.scheduler_helper import build_lr_scheduler
from lib.helpers.optimizer_helper import build_optimizer
from lib.helpers.utils_helper import create_logger, set_random_seed
from lib.helpers.trainer_helper import Trainer
from lib.helpers.save_helper import unwrap_model
from lib.models.monouav3d import build_monouav3d


def init_dist_pytorch(tcp_port, local_rank=None, backend=None):
    if mp.get_start_method(allow_none=True) != 'spawn':
        mp.set_start_method('spawn', force=True)

    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
    os.environ.setdefault('MASTER_PORT', str(tcp_port))
    os.environ.setdefault('RANK', '0')
    os.environ.setdefault('WORLD_SIZE', '1')

    if local_rank is None:
        local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    else:
        os.environ.setdefault('LOCAL_RANK', str(local_rank))

    backend = backend or ('nccl' if torch.cuda.is_available() else 'gloo')
    num_gpus = torch.cuda.device_count()
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank % num_gpus)

    dist.init_process_group(
        backend=backend,
        init_method='env://',
        timeout=datetime.timedelta(hours=12),
    )
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return local_rank, rank, world_size


def patch_msda_cpu_fallback():
    """Use the equivalent PyTorch implementation of deformable attention on CPU."""
    from lib.models.monouav3d.ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch
    import lib.models.monouav3d.ops.modules.ms_deform_attn as msda_module

    class CPUFallbackMSDeformAttnFunction:
        @staticmethod
        def apply(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
            return ms_deform_attn_core_pytorch(value, spatial_shapes, sampling_locations, attention_weights)

    msda_module.MSDeformAttnFunction = CPUFallbackMSDeformAttnFunction


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('yes', 'true', 't', '1', 'y'):
        return True
    if value in ('no', 'false', 'f', '0', 'n'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


parser = argparse.ArgumentParser(description='Train and evaluate MonoUAV3D on AntiUAV3D')
parser.add_argument('--config', dest='config', default='configs/monouav3d_real_test.yaml', help='settings of detection in yaml format')
parser.add_argument('--ckpt', default=None, help='checkpoint/output directory name under trainer.save_path/model_name')
parser.add_argument('-e', '--evaluate-only', '--evaluate_only', action='store_true', default=False, help='evaluation only')
parser.add_argument('--sync_bn', action='store_true', default=False, help='whether to use sync bn')
parser.add_argument('--local_rank', '--local-rank', dest='local_rank', type=int, default=None, help='local rank for distributed training')
parser.add_argument('--tcp_port', type=int, default=29600, help='tcp port for distrbuted training')
parser.add_argument('--distributed', nargs='?', const=True, default=False, type=str2bool, help='use distributed training')


def main():
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as config_file:
        cfg = yaml.safe_load(config_file)

    dist_train = args.distributed or int(os.environ.get('WORLD_SIZE', '1')) > 1
    if dist_train:
        print('using distributed mode')
        local_rank, rank, world_size = init_dist_pytorch(args.tcp_port, args.local_rank)
        total_gpus = world_size
        args.sync_bn = args.sync_bn or torch.cuda.is_available()
    else:
        print('using single gpu mode')
        total_gpus = 1
        rank = 0
        local_rank = 0

    use_msda_cpu_fallback = not torch.cuda.is_available()
    if use_msda_cpu_fallback:
        patch_msda_cpu_fallback()

    set_random_seed(cfg.get('random_seed', 444) + rank)

    model_name = cfg['model_name']
    if args.ckpt:
        cfg['ckpt'] = args.ckpt
        ckpt_source = 'command line --ckpt'
    else:
        ckpt_source = 'config ckpt' if cfg.get('ckpt') else 'config log_info'
    ckpt = cfg.get('ckpt') or cfg.get('log_info')
    if not ckpt:
        raise KeyError("Missing top-level 'ckpt' in config. Add `ckpt: <output_dir>` or pass `--ckpt <output_dir>`.")
    ckpt = str(ckpt)
    cfg['ckpt'] = ckpt
    output_path = os.path.join(cfg['trainer']['save_path'], model_name, ckpt)
    os.makedirs(output_path, exist_ok=True)

    run_timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(output_path, 'train.log.%s' % run_timestamp)
    logger = create_logger(log_file, rank=rank)
    print('rank: {}, local_rank: {}'.format(rank, local_rank))
    logger.info("Using checkpoint/output directory '{}' from {}".format(ckpt, ckpt_source))
    if use_msda_cpu_fallback:
        logger.info("CUDA is not available; using PyTorch MSDeformAttn CPU fallback. Evaluation will be slow.")

    tb_log_dir = os.path.join(output_path, 'tensorboard', run_timestamp)
    tb_log = (
        SummaryWriter(log_dir=tb_log_dir, flush_secs=30)
        if rank == 0 and not args.evaluate_only
        else None
    )
    if tb_log is not None:
        logger.info('TensorBoard log directory: %s' % tb_log_dir)

    train_loader, test_loader = build_dataloader(
        cfg, distributed=dist_train, evaluation_only=args.evaluate_only,
    )
    model = build_monouav3d(cfg)

    if dist_train:
        logger.info('Training in distributed mode : total_batch_size: %d' % (total_gpus * cfg['dataset']['batch_size']))
    else:
        logger.info('Training with a single process')

    if args.sync_bn:
        print('using sync batchnorm')
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    if dist_train:
        ddp_kwargs = {'find_unused_parameters': True}
        if torch.cuda.is_available():
            ddp_kwargs.update({
                'device_ids': [local_rank],
                'output_device': local_rank,
            })
        model = torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)

    logger.info(
        "----------- Model {} created, param count: {} -----------".format(
            cfg['model_name'], sum([m.numel() for m in model.parameters()])))

    tester = None
    if rank == 0:
        tester = Evaluator(cfg['tester'], unwrap_model(model), test_loader, logger, output_path, device)

    if args.evaluate_only:
        logger.info('###################  Evaluation Only  ##################')
        if tester is not None:
            tester.test_best()
        if dist_train:
            dist.barrier()
            dist.destroy_process_group()
        return

    optimizer = build_optimizer(cfg['optimizer'], model)
    lr_scheduler = build_lr_scheduler(cfg['lr_scheduler'], optimizer, last_epoch=-1)

    trainer = Trainer(rank=rank,
                      cfg=cfg['trainer'],
                      cfg_model=cfg['model'],
                      model=model,
                      optimizer=optimizer,
                      train_loader=train_loader,
                      lr_scheduler=lr_scheduler,
                      logger=logger,
                      output_dir=output_path,
                      tb_log=tb_log,
                      distributed=dist_train,
                      device=device)
    trainer.tester = tester

    logger.info('###################  Training  ##################')
    logger.info('Version: %s' % (cfg['log_info']))
    logger.info('Batch Size: %d' % (cfg['dataset']['batch_size']))
    logger.info('Learning Rate: %f' % (cfg['optimizer']['lr']))

    trainer.train()

    if dist_train:
        dist.barrier()

    if rank != 0:
        if dist_train:
            dist.destroy_process_group()
        return

    logger.info('###################  Final Best Checkpoint Evaluation  ##################')
    logger.info('Batch Size: %d' % (cfg['dataset']['batch_size']))
    logger.info('Split: %s' % (cfg['dataset']['test_split']))
    final_best = tester.test_best()
    final_message = (
        "Final best checkpoint result: checkpoint_epoch={}, best_epoch={}, "
        "saved_best_result={}, reevaluated_result={}".format(
            final_best['checkpoint_epoch'],
            final_best['best_epoch'],
            final_best['saved_best_result'],
            final_best['evaluated_result']))
    logger.info(final_message)
    print(final_message)

    if dist_train:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
