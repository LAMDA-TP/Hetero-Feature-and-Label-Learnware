""" modified from https://github.com/clabrugere/pytorch-scarf/blob/master/example/utils.py
"""

import torch
from torch import optim

from hetero_learnware.market.subspace.loss import (
    reconstruction_loss,
    supervised_loss,
    robust_supervised_loss,
    robust_regression_loss,
    self_supervised_contrastive_loss,
    supervised_contrastive_loss,
)
from torch.utils.data import DataLoader
from torch import nn
from typing import List
from hetero_learnware.data.utils import split_feature


def train_epoch_multi(
    models: List[nn.Module],
    system_engine: nn.Module,
    train_loaders: List[DataLoader],
    optimizer: optim.Optimizer,
    device: torch.device,
    task_type: str,
    learnware_feature_split_info: dict,
    loss_weights: dict,
    supervised_loss_type: str,
    robust_supervised_tau: float,
    robust_supervised_delta: float,
) -> float:
    for model in models:
        model.train()
    system_engine.train()

    total_epoch_loss = 0.0
    total_samples = 0

    for i, train_loader in enumerate(train_loaders):
        for batch in train_loader:
            bs_loss = 0
            if len(batch) == 5:
                x, y, weights, target_prob, reliability = batch
                target_prob = target_prob.to(device)
                reliability = reliability.to(device)
            else:
                x, y, weights = batch
                target_prob = None
                reliability = None
            x, y_true, weights = x.to(device), y.to(device), weights.to(device)
            feature_blocks_assignment = learnware_feature_split_info[
                "feature_block_assignments"
            ][i]

            x_list = split_feature(
                X=x,
                dim_list=learnware_feature_split_info["dim_list"],
                feature_blocks_assignment=feature_blocks_assignment,
            )
            temp_x_emb_list = []
            for j in feature_blocks_assignment:
                temp_x = x_list[j]
                temp_x_emb, temp_x_rec = models[j](temp_x)
                if loss_weights.get("weight_rec", 0) > 0:
                    loss_rec = reconstruction_loss(
                        temp_x, temp_x_rec, weights
                    ) * loss_weights.get("weight_rec")
                else:
                    loss_rec = 0
                bs_loss += loss_rec

                temp_x_emb_list.append(temp_x_emb)
            temp_x_emb_stack = torch.stack(temp_x_emb_list, dim=1)
            if loss_weights.get("weight_cont", 0) > 0:
                loss_cont = self_supervised_contrastive_loss(
                    features=temp_x_emb_stack,
                    weights=weights,
                    device=device,
                    use_weight=loss_weights.get("use_weight"),
                ) * loss_weights.get("weight_cont")
            else:
                loss_cont = 0
            bs_loss += loss_cont

            if loss_weights.get("weight_cont_supervised", 0) > 0:
                loss_cont_sup = supervised_contrastive_loss(
                    features=temp_x_emb_stack,
                    weights=weights,
                    labels=y_true,
                    device=device,
                    use_weight=loss_weights.get("use_weight"),
                ) * loss_weights.get("weight_cont_supervised")
            else:
                loss_cont_sup = 0
            bs_loss += loss_cont_sup

            temp_x_emb_mean = torch.mean(temp_x_emb_stack, dim=1)
            y_pred = system_engine(temp_x_emb_mean)
            if supervised_loss_type in ["robust_kl", "robust_huber"]:
                weight_supervised = loss_weights.get(
                    "weight_robust_supervised",
                    loss_weights.get("weight_supervised", 0),
                )
            else:
                weight_supervised = loss_weights.get("weight_supervised", 0)

            if weight_supervised is None:
                weight_supervised = loss_weights.get("weight_supervised", 0)

            if weight_supervised > 0:
                if supervised_loss_type == "robust_kl":
                    if task_type != "classification":
                        raise ValueError(
                            "robust_kl supervised loss is only supported for classification tasks."
                        )
                    if target_prob is None:
                        raise ValueError(
                            "robust_kl supervised loss requires target probabilities in the training dataset."
                        )
                    loss_supervised = (
                        robust_supervised_loss(
                            y_pred=y_pred,
                            target_prob=target_prob,
                            weights=weights,
                            reliability=reliability,
                            tau=robust_supervised_tau,
                        )
                        * weight_supervised
                    )
                elif supervised_loss_type == "robust_huber":
                    if task_type != "regression":
                        raise ValueError(
                            "robust_huber supervised loss is only supported for regression tasks."
                        )
                    loss_supervised = (
                        robust_regression_loss(
                            y_pred=y_pred,
                            y_true=y_true,
                            weights=weights,
                            delta=robust_supervised_delta,
                        )
                        * weight_supervised
                    )
                else:
                    loss_supervised = (
                        supervised_loss(y_pred, y_true, task_type, weights)
                        * weight_supervised
                    )
            else:
                loss_supervised = 0

            bs_loss += loss_supervised

            if bs_loss != 0:
                optimizer.zero_grad()
                bs_loss.backward()
                optimizer.step()

                total_epoch_loss += bs_loss.item()
                total_samples += len(weights)

    return total_epoch_loss / total_samples
