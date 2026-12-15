import os

import numpy as np
import torch
import tqdm

from .save_helper import get_checkpoint_state, load_checkpoint, save_checkpoint


class Trainer:
    def __init__(self,
                 rank,
                 cfg,
                 cfg_model,
                 model,
                 optimizer,
                 train_loader,
                 lr_scheduler,
                 logger,
                 output_dir,
                 tb_log,
                 distributed,
                 device):
        self.cfg = cfg
        self.cfg_model = cfg_model
        self.rank = rank
        self.distributed = distributed
        self.model = model
        self.tb_log = tb_log
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.lr_scheduler = lr_scheduler
        self.logger = logger
        self.epoch = 0
        self.global_step = 0
        self.best_result = 0
        self.best_epoch = 0
        self.device = device
        self.output_dir = output_dir
        self.tester = None

        # Each training process loads the same model and optimizer states when resuming.
        if cfg.get('pretrain_model'):
            load_checkpoint(model=self.model,
                            filename=cfg['pretrain_model'],
                            map_location=self.device,
                            logger=self.logger,
                            is_pretrain=True)

        if cfg.get('resume_model', None):
            resume_model_path = os.path.join(self.output_dir, "checkpoint_best.pth")
            self.epoch, self.best_result, self.best_epoch, self.global_step = load_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                filename=resume_model_path,
                map_location=self.device,
                logger=self.logger)

            self.lr_scheduler.last_epoch = self.epoch - 1
            if self.rank == 0:
                self.logger.info("Loading Checkpoint... Best Result:{}, Best Epoch:{}".format(self.best_result, self.best_epoch))
        self._barrier()

    def _barrier(self):
        if self.distributed and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    def train(self):
        start_epoch = self.epoch
        use_htl = self.cfg.get('hierarchical_task_learning', False)
        reduced_loss = None
        dynamic_loss_weightor = None
        if use_htl:
            init_loss = self.compute_init_loss()
            reduced_loss = self.select_loss(init_loss)
            dynamic_loss_weightor = HierarchicalTaskLearning(
                reduced_loss,
                self.cfg_model,
                stat_epoch_nums=self.cfg.get('htl_stat_epoch_nums', 5),
                total_epochs=self.cfg.get('htl_total_epochs', self.cfg['max_epoch']),
            )

        if self.rank == 0:
            progress_bar = tqdm.tqdm(range(start_epoch, self.cfg['max_epoch']), dynamic_ncols=True, leave=False, desc='epochs')
        best_result = self.best_result
        best_epoch = self.best_epoch
        for epoch in range(start_epoch, self.cfg['max_epoch']):
            sampler = getattr(self.train_loader, 'sampler', None)
            if hasattr(sampler, 'set_epoch'):
                sampler.set_epoch(epoch)

            dynamic_loss_weights = None
            depth_task_active = True
            if dynamic_loss_weightor is not None:
                dynamic_loss_weights = dynamic_loss_weightor.compute_weight(
                    reduced_loss, self.epoch
                )
                depth_weight = dynamic_loss_weights.get('loss_depth')
                depth_task_active = (
                    depth_weight is not None and depth_weight.item() > 0.0
                )
                if self.rank == 0:
                    weight_message = 'HTL Weights: ' + ', '.join(
                        '{}={:.4f}'.format(key, value.item())
                        for key, value in dynamic_loss_weights.items()
                        if '_inter_' not in key and not key.endswith(('_0', '_1', '_2'))
                    )
                    self.logger.info(weight_message)

            full_loss = self.train_one_epoch(
                epoch, dynamic_loss_weights=dynamic_loss_weights
            )
            if dynamic_loss_weightor is not None:
                reduced_loss = self.select_loss(full_loss)
            self.epoch += 1

            self.lr_scheduler.step()

            should_checkpoint = (self.epoch % self.cfg['save_frequency']) == 0
            if should_checkpoint:
                if self.rank == 0:
                    os.makedirs(self.output_dir, exist_ok=True)
                    ckpt_name = os.path.join(self.output_dir, 'checkpoint')
                    save_checkpoint(
                        get_checkpoint_state(self.model, self.optimizer, self.epoch, best_result, best_epoch, self.global_step),
                        ckpt_name)

                    if self.tester is not None and self.epoch % self.cfg['test_frequency'] == 0:
                        if not depth_task_active:
                            self.logger.info(
                                "Skip online evaluation at epoch {}: "
                                "HTL loss_depth weight is 0.".format(self.epoch)
                            )
                        else:
                            self.logger.info("Test Epoch {}".format(self.epoch))
                            self.tester.inference()
                            cur_result = self.tester.evaluate()
                            best_checkpoint = os.path.join(self.output_dir, 'checkpoint_best.pth')
                            if np.isfinite(cur_result) and (
                                    cur_result > best_result or not os.path.exists(best_checkpoint)):
                                best_result = cur_result
                                best_epoch = self.epoch
                                ckpt_name = os.path.join(self.output_dir, 'checkpoint_best')
                                save_checkpoint(
                                    get_checkpoint_state(self.model, self.optimizer, self.epoch, best_result, best_epoch, self.global_step),
                                    ckpt_name)
                            self.logger.info("Best Result:{}, epoch:{}".format(best_result, best_epoch))
                            print("Best Result:{}, epoch:{}".format(best_result, best_epoch))
                self._barrier()
            if self.rank == 0:
                progress_bar.update()

        self.logger.info("Best Result:{}, epoch:{}".format(best_result, best_epoch))
        if self.rank == 0 and self.tb_log is not None:
            self.tb_log.close()

    def train_one_epoch(self, epoch, dynamic_loss_weights=None):
        torch.set_grad_enabled(True)
        self.model.train()
        stat_dict = {}
        if self.rank == 0:
            print(">>>>>>> Epoch:", str(epoch) + ":")
            print_str = '[epoch]: [{}]' .format(epoch)
            progress_bar = tqdm.tqdm(total=len(self.train_loader), leave=(self.epoch+1 == self.cfg['max_epoch']), desc=print_str)

        for batch_idx, (inputs, calibs, trans_inv, targets, _) in enumerate(self.train_loader):
            inputs = inputs.to(self.device, non_blocking=True)
            calibs = calibs.to(self.device, non_blocking=True)
            for key in targets.keys():
                targets[key] = targets[key].to(self.device, non_blocking=True)
            img_sizes = targets['img_size']
            trans_inv = trans_inv.to(self.device, dtype=torch.float32)
            targets = self.prepare_targets(targets, inputs.shape[0])
            self.optimizer.zero_grad()
            detr_losses, detr_losses_dict_log, detr_losses_dict_raw = self.model(
                inputs,
                calibs,
                trans_inv,
                targets,
                img_sizes,
                dynamic_loss_weights=dynamic_loss_weights,
                return_loss_dict=True,
            )

            detr_losses.backward()
            self.optimizer.step()

            if self.rank == 0:
                loss_val = detr_losses.item()
                cur_lr = self.optimizer.param_groups[0]['lr']

                if batch_idx % 30 == 0:
                    flags = [True] * 5
                    print("----", batch_idx, "----")
                    print("%s: %.6f, %s: %.6f" % ("loss_detr", loss_val, "lr", cur_lr))
                    for key, val in detr_losses_dict_log.items():
                        if key == "loss_detr":
                            continue
                        if any(digit in key[-1] for digit in "012345"):
                            if flags[int(key[-1])]:
                                print("")
                                flags[int(key[-1])] = False
                        print("%s: %.2f, " % (key, val), end="")
                    print("")
                    print("")

                if self.tb_log is not None:
                    self.tb_log.add_scalar('train/loss', loss_val, self.global_step)
                    self.tb_log.add_scalar('meta_data/learning_rate', cur_lr, self.global_step)
                    for key, val in detr_losses_dict_log.items():
                        self.tb_log.add_scalar('train/%s' % key, val, self.global_step)

                depth_loss = detr_losses_dict_log.get('loss_depth')
                postfix = {
                    'loss': "{:.3f}".format(loss_val),
                    'lr': "{:.8f}".format(cur_lr),
                }
                if depth_loss is not None:
                    postfix['loss_depth'] = "{:.4f}".format(depth_loss)
                progress_bar.set_postfix(**postfix)
                progress_bar.update()

            for key, value in detr_losses_dict_raw.items():
                if key not in stat_dict:
                    stat_dict[key] = torch.zeros_like(value)
                stat_dict[key] += value.detach()

            self.global_step += 1
        if self.rank == 0:
            progress_bar.close()
        trained_batches = max(len(self.train_loader), 1)
        return {key: value / trained_batches for key, value in stat_dict.items()}

    @staticmethod
    def prepare_targets(targets, batch_size):
        """Remove padded objects per image and retain the full-image region targets."""
        object_fields = (
            'labels', 'boxes', 'depth', 'size_3d', 'roll_bin', 'roll_res',
            'pitch_bin', 'pitch_res', 'yaw_bin', 'yaw_res', 'boxes_3d', 'H_rot', 'z_geo',
        )
        targets_list = []
        for index in range(batch_size):
            mask = targets['mask_2d'][index]
            sample = {key: targets[key][index][mask] for key in object_fields}
            sample['obj_region'] = targets['obj_region'][index]
            targets_list.append(sample)
        return targets_list

    @torch.no_grad()
    def compute_init_loss(self):
        """Measure unweighted task losses before hierarchical task scheduling starts."""
        self.model.train()
        stat_dict = {}
        progress_bar = None
        if self.rank == 0:
            progress_bar = tqdm.tqdm(
                total=len(self.train_loader),
                leave=True,
                desc='HTL initial loss statistics',
            )

        for inputs, calibs, trans_inv, targets, _ in self.train_loader:
            inputs = inputs.to(self.device, non_blocking=True)
            calibs = calibs.to(self.device, non_blocking=True)
            for key in targets.keys():
                targets[key] = targets[key].to(self.device, non_blocking=True)
            img_sizes = targets['img_size']
            trans_inv = trans_inv.to(self.device, dtype=torch.float32)
            targets = self.prepare_targets(targets, inputs.shape[0])

            _, _, raw_loss_dict = self.model(
                inputs,
                calibs,
                trans_inv,
                targets,
                img_sizes,
                return_loss_dict=True,
            )
            for key, value in raw_loss_dict.items():
                if key not in stat_dict:
                    stat_dict[key] = torch.zeros_like(value)
                stat_dict[key] += value.detach()
            if progress_bar is not None:
                progress_bar.update()

        if progress_bar is not None:
            progress_bar.close()
        trained_batches = max(len(self.train_loader), 1)
        return {key: value / trained_batches for key, value in stat_dict.items()}

    @staticmethod
    def select_loss(loss_dict):
        """Select the main decoder losses used for hierarchical task scheduling."""
        selected_names = [
            'loss_region',
            'loss_ce',
            'loss_center',
            'loss_giou',
            'loss_bbox',
            'loss_depth_map',
            'loss_dim',
            'loss_angle',
            'loss_H_rot',
            'loss_z_geo',
            'loss_depth',
        ]
        return {name: loss_dict[name] for name in selected_names if name in loss_dict}


class HierarchicalTaskLearning:
    """Increase downstream task weights as their prerequisite tasks converge."""

    def __init__(self, init_loss, cfg_model, stat_epoch_nums=5, total_epochs=250):
        if not init_loss:
            raise ValueError('HTL requires at least one selected loss term')

        self.cfg_model = cfg_model
        self.index2term = list(init_loss.keys())
        self.term2index = {
            term: index for index, term in enumerate(self.index2term)
        }
        self.stat_epoch_nums = max(int(stat_epoch_nums), 3)
        self.total_epochs = max(int(total_epochs), 1)
        self.past_losses = []

        full_graph = {
            'loss_region': [],
            'loss_ce': [],
            'loss_center': [],
            'loss_giou': [],
            'loss_bbox': [],
            'loss_depth_map': ['loss_region'],
            'loss_dim': ['loss_center', 'loss_giou', 'loss_bbox'],
            'loss_angle': ['loss_center', 'loss_giou', 'loss_bbox'],
            'loss_H_rot': ['loss_dim', 'loss_angle'],
            'loss_z_geo': [
                'loss_giou',
                'loss_bbox',
                'loss_H_rot',
            ],
            'loss_depth': ['loss_z_geo'],
        }
        self.loss_graph = {
            term: [dependency for dependency in dependencies if dependency in init_loss]
            for term, dependencies in full_graph.items()
            if term in init_loss
        }

    @torch.no_grad()
    def compute_weight(self, current_loss, epoch):
        missing = set(self.index2term) - set(current_loss)
        if missing:
            raise KeyError('HTL current loss is missing terms: {}'.format(sorted(missing)))

        device = next(iter(current_loss.values())).device
        dtype = next(iter(current_loss.values())).dtype
        loss_weights = {
            term: torch.tensor(
                1.0 if not dependencies else 0.0,
                device=device,
                dtype=dtype,
            )
            for term, dependencies in self.loss_graph.items()
        }

        current_vector = torch.stack(
            [current_loss[term].detach() for term in self.index2term]
        ).unsqueeze(0)

        if len(self.past_losses) == self.stat_epoch_nums:
            past_loss = torch.cat(self.past_losses, dim=0)
            mean_diff = (past_loss[:-2] - past_loss[2:]).abs().mean(dim=0)
            if not hasattr(self, 'init_diff'):
                self.init_diff = mean_diff.clamp_min(1e-8)

            convergence = torch.clamp(
                1.0 - mean_diff / self.init_diff,
                min=0.0,
                max=1.0,
            )
            convergence = torch.nan_to_num(convergence, nan=0.0, posinf=0.0, neginf=0.0)
            time_value = min(max(float(epoch) / self.total_epochs, 0.0), 1.0)
            time_tensor = torch.tensor(time_value, device=device, dtype=dtype)

            for term, dependencies in self.loss_graph.items():
                if not dependencies:
                    continue
                controls = torch.stack(
                    [convergence[self.term2index[name]] for name in dependencies]
                )
                control_weight = controls.prod().pow(1.0 / len(dependencies))
                loss_weights[term] = torch.pow(
                    time_tensor, 1.0 - control_weight
                )

            self.past_losses.pop(0)

        self.past_losses.append(current_vector)

        aux_weights = {}
        for layer_index in range(self.cfg_model['dec_layers'] - 1):
            aux_weights.update({
                '{}_{}'.format(key, layer_index): value
                for key, value in loss_weights.items()
            })
        loss_weights.update(aux_weights)

        inter_weights = {}
        inter_keys = {'loss_ce', 'loss_bbox', 'loss_center', 'loss_giou'}
        for layer_index in range(self.cfg_model['dec_layers']):
            inter_weights.update({
                '{}_inter_{}'.format(key, layer_index): value
                for key, value in loss_weights.items()
                if key in inter_keys
            })
        loss_weights.update(inter_weights)
        return loss_weights
