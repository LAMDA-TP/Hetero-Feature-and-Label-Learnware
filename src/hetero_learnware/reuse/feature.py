import torch
import numpy as np
from typing import List

from learnware.learnware import Learnware
from hetero_learnware.market.market import HeteroLearnwareMarket
from hetero_learnware.data.utils import split_feature


def reconstruct_features(x_user, market, user_blocks, dim_list, assignments):
    """Encode once and fill each missing block once for the selected learnwares."""
    x = torch.tensor(x_user, dtype=torch.float32).to(market.get_device())
    blocks = split_feature(
        X=x, dim_list=dim_list, feature_blocks_assignment=user_blocks
    )
    embedding = market.embed(x, user_blocks)
    needed = sorted({idx for assignment in assignments for idx in assignment})
    for idx in needed:
        if idx not in user_blocks:
            blocks[idx] = market.decode_block(embedding, idx)
    reconstructed = [
        torch.cat([blocks[i] for i in assignment], dim=1) for assignment in assignments
    ]
    return reconstructed, embedding


def reuse_feature(
    learnware: Learnware,
    learnware_block_assignment: List,
    learnware_market: HeteroLearnwareMarket,
    x_user: np.ndarray,
    user_feature_block_assignment: List,
    dim_list: List,
    task_type: str,
    y_user: np.ndarray,
):
    reconstructed, x_user_emb = reconstruct_features(
        x_user,
        learnware_market,
        user_feature_block_assignment,
        dim_list,
        [learnware_block_assignment],
    )
    x_user_rec = reconstructed[0]

    x_user_rec = x_user_rec.cpu().detach().numpy()

    y_learnware = learnware.predict(x_user_rec)

    y_engine = learnware_market.system_engine(x_user_emb).cpu().detach().numpy()

    if task_type == "regression":
        y_engine = y_engine.squeeze()
        predictions = [y_engine, y_learnware]
        y_ensemble = np.mean(predictions, axis=0)
        predictions_with_user = [y_user, y_learnware]
        y_ensemble_with_user = np.mean(predictions_with_user, axis=0)
    elif task_type == "classification":
        classes = learnware.model.model.classes_
        classes = np.array([int(i) for i in classes])
        y_engine = y_engine[:, classes]
        predictions = [y_engine, y_learnware]
        y_ensemble = np.mean(predictions, axis=0)
        y_ensemble = np.argmax(y_ensemble, axis=-1)
        predictions_with_user = [y_user, y_learnware]
        y_ensemble_with_user = np.mean(predictions_with_user, axis=0)
        y_ensemble_with_user = np.argmax(y_ensemble_with_user, axis=-1)
    else:
        raise ValueError(
            "Unsupported task type. Choose 'classification' or 'regression'."
        )

    if task_type == "classification":
        results = {
            "y_engine": np.argmax(y_engine, axis=-1),
            "y_learnware": np.argmax(y_learnware, axis=-1),
            "y_ensemble": y_ensemble,
            "y_ensemble_with_user": y_ensemble_with_user,
        }
    else:
        results = {
            "y_engine": y_engine,
            "y_learnware": y_learnware,
            "y_ensemble": y_ensemble,
            "y_ensemble_with_user": y_ensemble_with_user,
        }

    return results


def average_reuse(
    recommend_learnware_list,
    learnware_block_assignment_list,
    learnware_market,
    X_test,
    user_prediction,
    user_feature_block_assignment,
    dim_list,
    task_type="classification",
):
    reconstructed, _ = reconstruct_features(
        X_test,
        learnware_market,
        user_feature_block_assignment,
        dim_list,
        learnware_block_assignment_list,
    )
    predictions = [
        learnware.predict(x.cpu().detach().numpy())
        for learnware, x in zip(recommend_learnware_list, reconstructed)
    ]
    prediction = np.mean(np.array(predictions), axis=0)
    if task_type == "classification":
        with_user = np.argmax(np.mean([user_prediction, prediction], axis=0), axis=-1)
        prediction = np.argmax(prediction, axis=-1)
    elif task_type == "regression":
        prediction = np.asarray(prediction).reshape(-1)
        with_user = np.mean(
            [np.asarray(user_prediction).reshape(-1), prediction], axis=0
        )
    else:
        raise ValueError(f"Invalid task type: {task_type}")
    return {"y_learnware": prediction, "y_ensemble_with_user": with_user}
