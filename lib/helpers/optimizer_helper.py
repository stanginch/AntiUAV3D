import math

import torch
from torch.optim import Optimizer


def build_optimizer(cfg, model):
    weights, biases = [], []
    for name, parameter in model.named_parameters():
        group = biases if 'bias' in name else weights
        group.append(parameter)

    parameters = [
        {'params': biases, 'weight_decay': 0},
        {'params': weights, 'weight_decay': cfg['wd']},
    ]
    return AdamW(parameters, lr=cfg['lr'])


class AdamW(Optimizer):
    """Use the original experiment’s AdamW update rule and optimizer state format."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0):
        if not 0.0 <= lr:
            raise ValueError(f'Invalid learning rate: {lr}')
        if not 0.0 <= eps:
            raise ValueError(f'Invalid epsilon value: {eps}')
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f'Invalid beta parameter at index 0: {betas[0]}')
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f'Invalid beta parameter at index 1: {betas[1]}')
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for parameter in group['params']:
                grad = parameter.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError('AdamW does not support sparse gradients')

                state = self.state[parameter]
                if not state:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(parameter)
                    state['exp_avg_sq'] = torch.zeros_like(parameter)

                # Update the first and second gradient moments, then apply bias correction.
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                state['step'] += 1
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denom = exp_avg_sq.sqrt().add_(group['eps'])
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = group['lr'] * math.sqrt(bias_correction2) / bias_correction1

                update = torch.mul(parameter, group['weight_decay']).addcdiv_(exp_avg, denom)
                parameter.add_(update, alpha=-step_size)
