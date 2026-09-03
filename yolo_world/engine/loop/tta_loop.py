# Copyright (c) OpenMMLab. All rights reserved.
import logging
from typing import Dict, List, Sequence, Union, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mmengine.evaluator import Evaluator
from mmengine.logging import HistoryBuffer, print_log
from mmengine.registry import LOOPS
from mmengine.structures import BaseDataElement
from mmengine.utils import is_list_of

from mmengine.runner.amp import autocast
from mmengine.runner.base_loop import BaseLoop
import torch.optim as optim
from torchvision.ops import box_iou

def connected_components(adj: torch.Tensor):
    N = adj.size(0)
    device = adj.device
    comp = torch.full((N,), -1, dtype=torch.long, device=device)
    if N == 0:
        return comp, 0

    adj = adj.bool()
    adj = adj.clone() 
    adj.fill_diagonal_(False)

    adjfT = adj.to(torch.float32).t().contiguous()

    cid = 0
    unassigned = torch.ones(N, dtype=torch.bool, device=device)
    while unassigned.any():
        # pick next seed
        n = torch.nonzero(unassigned, as_tuple=False)[0, 0]
        visited  = torch.zeros(N, dtype=torch.bool, device=device)
        frontier = torch.zeros(N, dtype=torch.bool, device=device)
        frontier[n] = True

        while True:
            visited |= frontier
            neigh = adjfT.mv(frontier.to(adjfT.dtype)) > 0
            frontier = neigh & (~visited)
            if not frontier.any():
                break
        comp[visited] = cid
        unassigned[visited] = False
        cid += 1

    return comp, cid


def iou_weighted_entropy(
    logits: torch.Tensor,        # (N,C) or (1,N,C)
    boxes_xyxy: torch.Tensor,    # (N,4) or (1,N,4)
    iou_thresh: float = 0.5,
    gamma: float = 1.0,          
    eps: float = 1e-12,
):
    p = logits
    bx = boxes_xyxy
    if p.ndim == 3 and p.size(0) == 1:  p = p.squeeze(0)   # (N,C)
    if bx.ndim == 3 and bx.size(0) == 1: bx = bx.squeeze(0) # (N,4)
    assert p.ndim == 2 and bx.ndim == 2 and bx.size(-1) == 4
    N, C = p.shape
    if N == 0:
        return p.new_tensor(0., requires_grad=True)

    q = torch.softmax(logits/1., dim=-1)
    ent = -(q * q.log()).sum(dim=-1)                        # (N,)

    # --- weight_calculate ---
    with torch.no_grad():
        cls = p.detach().argmax(dim=1)                      # (N,)
        size_w = torch.ones(N, device=p.device, dtype=p.dtype)

        if iou_thresh >= 1.0:
            size_w.fill_(1.0)

        elif iou_thresh <= 0.0:
            for c in cls.unique():
                idx = (cls == c).nonzero(as_tuple=False).squeeze(1)
                m = idx.numel()
                if m > 0:
                    size_w[idx] = torch.tensor(float(m), device=p.device, dtype=p.dtype)

        else:
            for c in cls.unique():
                idx = (cls == c).nonzero(as_tuple=False).squeeze(1)
                m = idx.numel()
                if m <= 1:
                    if m == 1:
                        size_w[idx] = 1.0
                    continue

                sub_iou = box_iou(bx[idx], bx[idx])         # (m,m)
                adj = (sub_iou >= iou_thresh)
                adj.fill_diagonal_(False)

                comp_c, K = connected_components(adj)      # (m,), int
                sizes = torch.bincount(comp_c, minlength=K).to(p.dtype)  # (K,)
                size_w[idx] = sizes[comp_c]                 # (m,)

    # Calculate IWE loss
    w = size_w.detach().clamp_min(1e-3).pow(gamma)          # (N,)
    loss = (w * ent).sum() / (w.sum() + eps)
    return loss


@LOOPS.register_module()
class TTALoop(BaseLoop):
    def __init__(self,
                 runner,
                 dataloader: Union[DataLoader, dict],
                 evaluator: Union[Evaluator, dict, list],
                 fp16: bool = False):
        super().__init__(runner, dataloader)

        # Build evaluator
        if isinstance(evaluator, dict) or isinstance(evaluator, list):
            self.evaluator = runner.build_evaluator(evaluator)
        else:
            self.evaluator = evaluator

        # Propagate dataset metainfo if available
        if hasattr(self.dataloader.dataset, 'metainfo'):
            self.evaluator.dataset_meta = self.dataloader.dataset.metainfo
            self.runner.visualizer.dataset_meta = \
                self.dataloader.dataset.metainfo
        else:
            print_log(
                f"Dataset {self.dataloader.dataset.__class__.__name__} has no "
                "metainfo. `dataset_meta` in evaluator, metric and "
                "visualizer will be None.",
                logger='current',
                level=logging.WARNING)

        self.fp16 = fp16
        self.test_loss: Dict[str, HistoryBuffer] = dict()

        self.proj_params = []
        self.adapter_params = []
        for p in runner.model.parameters():
            p.requires_grad_(False)
        
        for name, p in runner.model.named_parameters():
            if 'adapter' in name:
                p.requires_grad_(True)
                self.adapter_params.append(p)

        for name, p in runner.model.named_parameters():
            if 'text_proj' in name:
                p.requires_grad_(True)
                self.proj_params.append(p)

        tta_lr = self.runner.cfg.tta_lr
        self.adapt_opt = optim.AdamW([
            {"params": self.adapter_params,  "lr": tta_lr.adapters},
            {"params": self.proj_params,  "lr": tta_lr.t_proj},],
            weight_decay=0
        )

    def run(self) -> dict:
        """Launch test with per-batch prompt adaptation."""

        self.runner.call_hook('before_test')
        self.runner.call_hook('before_test_epoch')
        self.runner.model.eval()
        # clear test losses
        self.test_loss.clear()
        #save paramateres to reset
        self._orig_adap_params = [p.detach().clone() for p in self.adapter_params]
        self._orig_proj_params = [p.detach().clone() for p in self.proj_params]
        self.train_param = tuple(self.adapter_params + self.proj_params)
        for idx, data_batch in enumerate(self.dataloader):
            self._adapt_and_test(idx, data_batch)

        metrics = self.evaluator.evaluate(len(self.dataloader.dataset))

        # include loss metrics if any
        if self.test_loss:
            loss_dict = _parse_losses(self.test_loss, 'test')
            metrics.update(loss_dict)

        self.runner.call_hook('after_test_epoch', metrics=metrics)
        self.runner.call_hook('after_test')
        return metrics

    def _adapt_and_test(self, idx: int, data_batch: Sequence[dict]) -> None:
        """1) IWE and inference"""
        # --- (A) Adaptation phase ---
        self.runner.model.train()
        for p in self.train_param:
            p.requires_grad_(True)
        self.adapt_opt.zero_grad(set_to_none=True)
        iwe_loss = self._adapt_forward_loss(data_batch)
        torch.autograd.backward(iwe_loss, inputs = self.train_param)
        self.adapt_opt.step()

        #breakpoint()
        # --- (B) Inference phase ---
        self.runner.model.eval()
        with torch.no_grad():
            with autocast(enabled=self.fp16):
                outputs = self.runner.model.test_step(data_batch)
        # Record losses and metrics
        outputs, self.test_loss = _update_losses(outputs, self.test_loss)
        self.evaluator.process(data_samples=outputs, data_batch=data_batch)
        self.runner.call_hook(
            'after_test_iter',
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs)
        with torch.no_grad():
            for i, p in enumerate(self.adapter_params):
                p.data.copy_(self._orig_adap_params[i])
            for i, p in enumerate(self.proj_params):
                p.data.copy_(self._orig_proj_params[i])

    def _adapt_forward_loss(self, data_batch):
        raw_logits_list, bbox_preds = self.runner.model.forward_for_adaptation(data_batch)
        N = 600
        indices = raw_logits_list.mean(2).squeeze(0).topk(min(N, raw_logits_list.size(1))).indices
        raw_logits_list = raw_logits_list[0].index_select(0, indices)
        bbox_preds = bbox_preds[0].index_select(0, indices)
        gamma = getattr(self.runner.cfg, "gamma", 1.1)
        return iou_weighted_entropy(
            logits=raw_logits_list,
            boxes_xyxy=bbox_preds,
            iou_thresh=self.runner.cfg.tta_lr['iou_thresh'],
            gamma=gamma
        )

def _parse_losses(losses: Dict[str, HistoryBuffer],
                  stage: str) -> Dict[str, float]:
    """Parses the raw losses of the network.

    Args:
        losses (dict): raw losses of the network.
        stage (str): The stage of loss, e.g., 'val' or 'test'.

    Returns:
        dict[str, float]: The key is the loss name, and the value is the
        average loss.
    """
    all_loss = 0
    loss_dict: Dict[str, float] = dict()

    for loss_name, loss_value in losses.items():
        avg_loss = loss_value.mean()
        loss_dict[loss_name] = avg_loss
        if 'loss' in loss_name:
            all_loss += avg_loss

    loss_dict[f'{stage}_loss'] = all_loss
    return loss_dict


def _update_losses(outputs: list, losses: dict) -> Tuple[list, dict]:
    """Update and record the losses of the network.

    Args:
        outputs (list): The outputs of the network.
        losses (dict): The losses of the network.

    Returns:
        list: The updated outputs of the network.
        dict: The updated losses of the network.
    """
    if isinstance(outputs[-1],
                  BaseDataElement) and outputs[-1].keys() == ['loss']:
        loss = outputs[-1].loss  # type: ignore
        outputs = outputs[:-1]
    else:
        loss = dict()

    for loss_name, loss_value in loss.items():
        if loss_name not in losses:
            losses[loss_name] = HistoryBuffer()
        if isinstance(loss_value, torch.Tensor):
            losses[loss_name].update(loss_value.item())
        elif is_list_of(loss_value, torch.Tensor):
            for loss_value_i in loss_value:
                losses[loss_name].update(loss_value_i.item())
    return outputs, losses

