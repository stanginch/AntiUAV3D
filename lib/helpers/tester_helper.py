import os

import torch
import tqdm

from .decode_helper import decode_detections, extract_dets_from_outputs
from .save_helper import load_checkpoint


class Evaluator:
    def __init__(self, cfg, model, dataloader, logger, output_dir, device):
        self.cfg = cfg
        self.model = model
        self.dataloader = dataloader
        self.max_objs = dataloader.dataset.max_objs
        self.output_dir = output_dir
        self.device = device
        self.logger = logger
        self.results = {}

    def test_best(self):
        """Reload the best validation checkpoint and run a separate evaluation."""
        checkpoint_path = os.path.join(self.output_dir, "checkpoint_best.pth")
        epoch, saved_best_result, best_epoch, _ = load_checkpoint(
            model=self.model,
            filename=checkpoint_path,
            logger=self.logger,
        )
        self.logger.info(
            "Loaded best checkpoint: path=%s, epoch=%s, best_epoch=%s, saved_best_result=%s",
            checkpoint_path, epoch, best_epoch, saved_best_result,
        )
        self.inference()
        return {
            'checkpoint_epoch': epoch,
            'best_epoch': best_epoch,
            'saved_best_result': saved_best_result,
            'evaluated_result': self.evaluate(),
        }

    @torch.no_grad()
    def inference(self):
        self.model.eval()
        self.results = {}

        for inputs, calibs, trans_inv, _, info in tqdm.tqdm(self.dataloader, desc='Evaluation Progress'):
            inputs = inputs.to(self.device)
            calibs = calibs.to(self.device)
            img_sizes = info['img_size_raw'].to(self.device)
            trans_inv = trans_inv.to(self.device, dtype=torch.float32)

            outputs = self.model(inputs, calibs, trans_inv, None, img_sizes)
            dets = extract_dets_from_outputs(outputs, info, self.max_objs).cpu().numpy()
            info = {
                key: value.cpu().numpy() if isinstance(value, torch.Tensor) else value
                for key, value in info.items()
            }
            decode_detections(
                dets=dets,
                annos=self.results,
                dataset=self.dataloader.dataset,
                info=info,
                calibs=calibs,
                threshold=self.cfg['threshold'],
            )

    def evaluate(self):
        results_dir = os.path.join(self.output_dir, 'outputs', 'data')
        os.makedirs(results_dir, exist_ok=True)

        det_annos = self.dataloader.dataset.match_pred_gt(self.results)
        report, uds = self.dataloader.dataset.evaluate(
            annos=det_annos,
            results_dir=results_dir,
            logger=self.logger,
        )
        self.logger.info(report)
        self.logger.info('Result is save to %s', results_dir)
        self.logger.info('****************Evaluation done.*****************')
        return uds
