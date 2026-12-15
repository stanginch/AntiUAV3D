import torch
from torch.utils.data import DataLoader

from lib.datasets.antiuav3d_real.real import AntiUAV3DRealDataset
from lib.datasets.antiuav3d_sim.sim import AntiUAV3DSimDataset


def build_dataloader(cfg, distributed=False, evaluation_only=False):
    dataset_cfg = cfg['dataset']
    dataset_classes = {
        'antiuav3d_real': AntiUAV3DRealDataset,
        'antiuav3d_sim': AntiUAV3DSimDataset,
    }
    dataset_type = dataset_cfg['type']
    if dataset_type not in dataset_classes:
        raise NotImplementedError(f'{dataset_type} dataset is not supported')

    dataset_class = dataset_classes[dataset_type]
    batch_size = dataset_cfg['batch_size']
    test_set = dataset_class(split=dataset_cfg['test_split'], cfg=dataset_cfg)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    if evaluation_only:
        return None, test_loader

    train_set = dataset_class(split=dataset_cfg['train_split'], cfg=dataset_cfg)
    sampler = torch.utils.data.distributed.DistributedSampler(train_set) if distributed else None
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=(sampler is None),
        pin_memory=True,
        sampler=sampler,
    )
    return train_loader, test_loader
