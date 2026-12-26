import torch
import torch.nn.functional as F


def reconstruction_loss(
    x: torch.Tensor, x_rec: torch.Tensor, weights: torch.Tensor = None
) -> torch.Tensor:
    """Compute the weighted reconstruction loss between the original and the reconstructed samples.
       If weights are provided, the loss is weighted by the sample weights.

    Args:
        x (torch.Tensor): Original samples.
        x_rec (torch.Tensor): Reconstructed samples.
        weights (torch.Tensor, optional): Weights for each sample, defaults to None.

    Returns:
        torch.Tensor: The computed loss.
    """
    mse = F.mse_loss(x_rec, x, reduction="none").mean(dim=1)

    if weights is not None:
        weights = weights.view(-1)
        weighted_mse = mse * weights
        loss = torch.sum(weighted_mse) / torch.sum(weights)
    else:
        loss = torch.mean(mse)

    return loss


def supervised_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    task_type: str,
    weights: torch.Tensor = None,
) -> torch.Tensor:
    """Compute the supervised loss using either MSE or NLL, potentially weighted by sample weights.

    Args:
        y_pred (torch.Tensor): Predicted labels or values.
        y_true (torch.Tensor): True labels or values.
        task_type (str): Type of task ('classification' or 'regression').
        weights (torch.Tensor, optional): Weights for each sample, defaults to None.

    Returns:
        torch.Tensor: Computed loss.
    """
    if task_type == "regression":
        if y_true.shape != y_pred.shape:
            y_true = y_true.view_as(y_pred)
        loss = F.mse_loss(y_pred, y_true, reduction="none")
        if weights is not None:
            weights = weights.view(-1, *([1] * (loss.dim() - 1)))
            loss = loss * weights
            return torch.sum(loss) / torch.sum(weights)
        else:
            return torch.mean(loss)
    elif task_type == "classification":
        log_prob = torch.log(torch.clamp(y_pred, min=1e-12))
        loss = F.nll_loss(log_prob, y_true, reduction="none")
        if weights is not None:
            weights = weights.view(-1)
            loss = loss * weights
            return torch.sum(loss) / torch.sum(weights)
        else:
            return torch.mean(loss)
    else:
        raise ValueError(
            f"Task type {task_type} not supported. Use 'classification' or 'regression'"
        )


def robust_regression_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    weights: torch.Tensor = None,
    delta: float = 0.8,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute weighted Huber loss for regression targets."""
    if delta <= 0:
        raise ValueError("delta must be positive.")
    if y_true.shape != y_pred.shape:
        y_true = y_true.view_as(y_pred)

    abs_error = torch.abs(y_pred - y_true)
    quadratic = torch.minimum(abs_error, abs_error.new_tensor(delta))
    linear = abs_error - quadratic
    loss = 0.5 * quadratic.pow(2) + delta * linear

    if weights is None:
        return torch.mean(loss)

    weights = weights.view(-1, *([1] * (loss.dim() - 1)))
    weight_sum = torch.sum(weights)
    if weight_sum <= eps:
        return torch.mean(loss) * 0
    return torch.sum(loss * weights) / weight_sum


def temperature_scale_probabilities(
    prob: torch.Tensor,
    tau: float = 1.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    if tau <= 0:
        raise ValueError("tau must be positive.")
    prob = torch.clamp(prob, min=eps)
    prob = prob / torch.sum(prob, dim=1, keepdim=True)
    if tau != 1.0:
        prob = torch.pow(prob, 1.0 / tau)
        prob = prob / torch.sum(prob, dim=1, keepdim=True)
    return prob


def robust_supervised_loss(
    y_pred: torch.Tensor,
    target_prob: torch.Tensor,
    weights: torch.Tensor = None,
    reliability: torch.Tensor = None,
    tau: float = 1.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute reliability-weighted KL loss between target and predicted probabilities."""
    target_prob = temperature_scale_probabilities(target_prob, tau=tau, eps=eps)
    pred_prob = temperature_scale_probabilities(y_pred, tau=tau, eps=eps)
    log_pred_prob = torch.log(torch.clamp(pred_prob, min=eps))
    loss = F.kl_div(log_pred_prob, target_prob, reduction="none").sum(dim=1)

    if weights is not None:
        weights = weights.view(-1)
    else:
        weights = torch.ones_like(loss)

    if reliability is not None:
        weights = weights * reliability.view(-1)

    weight_sum = torch.sum(weights)
    if weight_sum <= eps:
        return torch.mean(loss) * 0
    return torch.sum(loss * weights) / weight_sum


def self_supervised_contrastive_loss(
    features: torch.Tensor,
    weights: torch.Tensor,
    device,
    temperature=10,
    base_temperature=10,
    use_weight=False,
):
    """
    Compute the self-supervised VPCL loss.

    Parameters
    ----------
    features : torch.Tensor
        The encoded features of multiple partitions of input tables, with shape (bs, n_partition, proj_dim).

    Returns
    -------
    torch.Tensor
        The computed self-supervised VPCL loss.
    """
    if features.shape[1] < 2:
        raise ValueError("Contrastive loss requires at least two feature blocks.")
    batch_size = features.shape[0]
    labels = torch.arange(batch_size, dtype=torch.long, device=device).view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(device)

    contrast_count = features.shape[1]
    # [[0,1],[2,3]] -> [0,2,1,3]
    contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
    anchor_feature = contrast_feature
    anchor_count = contrast_count
    anchor_dot_contrast = torch.div(
        torch.matmul(anchor_feature, contrast_feature.T), temperature
    )
    logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
    logits = anchor_dot_contrast - logits_max.detach()
    mask = mask.repeat(anchor_count, contrast_count)
    logits_mask = torch.scatter(
        torch.ones_like(mask),
        1,
        torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
        0,
    )
    mask = mask * logits_mask
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

    mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

    loss = -(temperature / base_temperature) * mean_log_prob_pos

    if use_weight:
        loss = loss.view(anchor_count, batch_size)
        loss = loss * weights
        loss = loss.mean()
        loss = loss / (anchor_count * (anchor_count - 1) * batch_size)
    else:
        loss = loss.view(anchor_count, batch_size).mean()
        loss = loss / (anchor_count * batch_size * (anchor_count - 1))

    return loss


def supervised_contrastive_loss(
    features: torch.Tensor,
    weights: torch.Tensor,
    labels: torch.Tensor,
    device,
    temperature=10,
    base_temperature=10,
    use_weight=False,
):
    """Compute the supervised VPCL loss.

    Parameters
    ----------
    features: torch.Tensor
        the encoded features of multiple partitions of input tables, with shape ``(bs, n_partition, proj_dim)``.

    labels: torch.Tensor
        the class labels to be used for building positive/negative pairs in VPCL.

    Returns
    -------
    loss: torch.Tensor
        the computed VPCL loss.

    """
    if features.shape[1] < 2:
        raise ValueError("Contrastive loss requires at least two feature blocks.")
    labels = labels.contiguous().view(-1, 1)
    batch_size = features.shape[0]
    mask = torch.eq(labels, labels.T).float().to(device)

    contrast_count = features.shape[1]
    contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)

    anchor_feature = contrast_feature
    anchor_count = contrast_count

    anchor_dot_contrast = torch.div(
        torch.matmul(anchor_feature, contrast_feature.T), temperature
    )
    # for numerical stability
    logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
    logits = anchor_dot_contrast - logits_max.detach()
    mask = mask.repeat(anchor_count, contrast_count)
    # mask-out self-contrast cases
    logits_mask = torch.scatter(
        torch.ones_like(mask),
        1,
        torch.arange(batch_size * anchor_count).view(-1, 1).to(features.device),
        0,
    )
    mask = mask * logits_mask
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

    mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

    loss = -(temperature / base_temperature) * mean_log_prob_pos

    if use_weight:
        loss = loss.view(anchor_count, batch_size)
        loss = loss * weights
        loss = loss.mean()
        loss = loss / (anchor_count * (anchor_count - 1) * batch_size)
    else:
        loss = loss.view(anchor_count, batch_size).mean()
        loss = loss / (
            anchor_count * batch_size * (anchor_count - 1)
        )  # Use a fixed denominator because the number of positive pairs varies by batch.

    return loss
