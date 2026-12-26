import torch
import numpy as np
from typing import List
from loguru import logger

from learnware.learnware import Learnware
from hetero_learnware.market.market import HeteroLearnwareMarket
from .feature import reconstruct_features
from .ensemble import ModelEnsembleOptimizer
from hetero_learnware.specifications import LabeledSpecificationCLS


class LearnwareReuseCLS:
    def __init__(
        self,
        learnware_list: List[Learnware],
        learnware_block_assignment_list: List[List],
        learnware_market: HeteroLearnwareMarket,
    ):
        self.learnware_list = learnware_list
        self.learnware_block_assignment_list = learnware_block_assignment_list
        self.learnware_market = learnware_market
        self.device = learnware_market.get_device()
        self.optimal_weights = np.ones(2) / 2

    def fit(
        self,
        user_requirement: LabeledSpecificationCLS,
        user_feature_block_assignment: List,
        dim_list: List,
        class_list: List,
    ):
        self.user_feature_block_assignment = user_feature_block_assignment
        self.dim_list = dim_list
        self.class_list = class_list

        x = user_requirement.get_z()
        weights = user_requirement.get_beta()
        y = user_requirement.get_y()
        y = y.astype(int)
        res, predict_proba = self.predict(x)
        probabilities = [
            predict_proba["learnware_prediction"],
            predict_proba["system_engine_prediction"],
        ]
        optimizer = ModelEnsembleOptimizer(
            probabilities, y, self.class_list, sample_weights=weights
        )
        optimal_weights = optimizer.optimize_weights()
        self.optimal_weights = optimal_weights
        logger.trace("Optimal ensemble weights = {}", self.optimal_weights)

    def predict(
        self,
        x_user: np.ndarray,
    ):
        x_user_rec_list, x_user_emb = reconstruct_features(
            x_user,
            self.learnware_market,
            self.user_feature_block_assignment,
            self.dim_list,
            self.learnware_block_assignment_list,
        )

        predictions = self._aggregate_learnware_list_prediction(
            x_user_rec_list, self.class_list
        )

        system_engine_prediction = self.learnware_market.system_engine(x_user_emb)
        system_engine_prediction = system_engine_prediction.cpu().detach().numpy()
        system_engine_prediction = self._simplify_system_engine_prediction(
            system_engine_prediction, self.class_list
        )

        res, predict_proba = self._ensemble_prediction(
            learnwares_prediction=predictions,
            system_engine_prediction=system_engine_prediction,
            class_list=self.class_list,
        )

        return res, predict_proba

    def _simplify_system_engine_prediction(
        self, system_engine_prediction: np.ndarray, class_list: List
    ):
        system_engine_prediction = system_engine_prediction[:, np.array(class_list)]
        return system_engine_prediction

    def _aggregate_learnware_list_prediction(
        self, x_user_rec_list: List[torch.Tensor], class_list: List
    ) -> List[np.ndarray]:
        predictions = []
        for i, (x_user_rec, target_class) in enumerate(
            zip(x_user_rec_list, class_list)
        ):
            prediction = self.learnware_list[i].predict(
                x_user_rec.cpu().detach().numpy()
            )
            model_classes = list(self.learnware_list[i].model.model.classes_)
            index = model_classes.index(target_class)
            predictions.append(prediction[:, index])

        return np.array(predictions).T

    def _ensemble_prediction(
        self,
        learnwares_prediction: np.ndarray,
        system_engine_prediction: np.ndarray,
        class_list: List,
    ):
        predictions = {
            "learnware_prediction": learnwares_prediction,
            "system_engine_prediction": system_engine_prediction,
            # Apply the same normalization used to fit optimal_weights.
            "lw_system": [
                ModelEnsembleOptimizer._normalize(learnwares_prediction),
                ModelEnsembleOptimizer._normalize(system_engine_prediction),
            ],
        }
        predict_proba = {
            "learnware_prediction": learnwares_prediction,
            "system_engine_prediction": system_engine_prediction,
        }

        results = {}
        for key, preds in predictions.items():
            if isinstance(preds, list):
                predictions[key] = np.sum(
                    [w * p for w, p in zip(self.optimal_weights, preds)], axis=0
                )
            predict_labels = np.argmax(predictions[key], axis=-1)
            predict_labels = np.array([class_list[int(i)] for i in predict_labels])
            results[key] = predict_labels

        return results, predict_proba


class LearnwareReuseCLSTopK(LearnwareReuseCLS):
    def __init__(
        self,
        learnware_list_per_class: List[List[Learnware]],
        learnware_block_assignment_list_per_class: List[List[List]],
        mmd_list_per_class: List[List[float]],
        learnware_market: HeteroLearnwareMarket,
        temperature: float = 1.0,
    ):
        self.learnware_list_per_class = learnware_list_per_class
        self.learnware_block_assignment_list_per_class = (
            learnware_block_assignment_list_per_class
        )
        self.mmd_list_per_class = mmd_list_per_class
        self.temperature = temperature
        self.class_slices = []

        learnware_list = []
        learnware_block_assignment_list = []
        for class_learnwares, class_block_assignments in zip(
            learnware_list_per_class, learnware_block_assignment_list_per_class
        ):
            start = len(learnware_list)
            learnware_list.extend(class_learnwares)
            learnware_block_assignment_list.extend(class_block_assignments)
            end = len(learnware_list)
            self.class_slices.append(slice(start, end))

        super().__init__(
            learnware_list=learnware_list,
            learnware_block_assignment_list=learnware_block_assignment_list,
            learnware_market=learnware_market,
        )

    def _aggregate_learnware_list_prediction(
        self, x_user_rec_list: List[torch.Tensor], class_list: List
    ) -> List[np.ndarray]:
        predictions = []
        for class_idx, target_class in enumerate(class_list):
            class_slice = self.class_slices[class_idx]
            class_predictions = []

            for learnware, x_user_rec in zip(
                self.learnware_list[class_slice], x_user_rec_list[class_slice]
            ):
                prediction = learnware.predict(x_user_rec.cpu().detach().numpy())
                model_classes = list(learnware.model.model.classes_)
                index = model_classes.index(target_class)
                class_predictions.append(prediction[:, index])

            class_predictions = np.array(class_predictions).T
            class_weights = self._get_topk_weights(self.mmd_list_per_class[class_idx])
            predictions.append(class_predictions @ class_weights)

        return np.array(predictions).T

    def _get_topk_weights(self, mmds: List[float]) -> np.ndarray:
        if self.temperature <= 0:
            raise ValueError("temperature must be positive.")
        scores = np.array(mmds, dtype=float)
        scores = -(scores - np.min(scores)) / self.temperature
        weights = np.exp(scores)
        weights = weights / np.sum(weights)
        return weights
