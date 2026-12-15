from torch.optim.lr_scheduler import LambdaLR


def build_lr_scheduler(cfg, optimizer, last_epoch):
    """Decay the learning rate at the epochs specified in the experiment configuration."""

    def decay_at_epoch(epoch):
        decay = 1
        for step in cfg['decay_list']:
            if epoch >= step:
                decay *= cfg['decay_rate']
        return decay

    return LambdaLR(optimizer, decay_at_epoch, last_epoch=last_epoch)
