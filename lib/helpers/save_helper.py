import os

import torch


def unwrap_model(model):
    if isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
        return model.module
    return model


def get_checkpoint_state(model, optimizer, epoch, best_result, best_epoch, global_step):
    model_state = unwrap_model(model).state_dict()
    model_state_cpu = type(model_state)((key, value.cpu()) for key, value in model_state.items())
    return {
        'epoch': epoch,
        'model_state': model_state_cpu,
        'optimizer_state': optimizer.state_dict(),
        'best_result': best_result,
        'best_epoch': best_epoch,
        'global_step': global_step,
    }


def save_checkpoint(state, filename):
    torch.save(state, f'{filename}.pth')


def load_checkpoint(model, filename, optimizer=None, map_location='cpu', logger=None, is_pretrain=False):
    if not os.path.isfile(filename):
        raise FileNotFoundError(filename)

    if logger is not None:
        logger.info("==> Loading from checkpoint '%s'", filename)

    # Historical checkpoints store the complete model and optimizer states.
    checkpoint = torch.load(filename, map_location=map_location, weights_only=False)
    if is_pretrain:
        load_pretrained_weights(unwrap_model(model), checkpoint, logger)
    elif checkpoint.get('model_state') is not None:
        unwrap_model(model).load_state_dict(strip_module_prefix(checkpoint['model_state']))

    if optimizer is not None and checkpoint.get('optimizer_state') is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state'])

    if logger is not None:
        logger.info("==> Done")

    return (
        checkpoint.get('epoch', -1),
        checkpoint.get('best_result', 0.0),
        checkpoint.get('best_epoch', 0.0),
        checkpoint.get('global_step', 0),
    )


def strip_module_prefix(state):
    return {key.removeprefix('module.'): value for key, value in state.items()}


def load_pretrained_weights(model, checkpoint, logger):
    # Real and synthetic presets use different query counts and depth ranges. Transfer weights with matching shapes.
    state = checkpoint.get('model', checkpoint.get('model_state', checkpoint))
    model_state = model.state_dict()
    filtered = {}
    skipped = []
    for key, value in strip_module_prefix(state).items():
        if key in model_state and model_state[key].shape == value.shape:
            filtered[key] = value
        else:
            expected_shape = model_state[key].shape if key in model_state else None
            skipped.append((key, f'shape {tuple(value.shape)} -> {expected_shape}'))

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    message = '[safe load] loaded: {}, skipped: {}, missing: {}, unexpected: {}'.format(
        len(filtered), len(skipped), len(missing), len(unexpected))
    if logger is not None:
        logger.info(message)
        for key, reason in skipped[:8]:
            logger.info('  skip: %s %s', key, reason)
