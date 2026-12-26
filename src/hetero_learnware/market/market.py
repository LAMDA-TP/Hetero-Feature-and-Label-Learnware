from learnware.learnware import Learnware
from hetero_learnware.specifications import (
    LabeledSpecification,
    SystemSpecification,
    MMDDistance,
    LabeledSpecificationCLS,
)
from typing import List
from hetero_learnware.market.subspace import (
    train_epoch_multi,
    AutoEncoder,
    AEDataset,
    TableResNet,
)
from hetero_learnware.data.utils import split_feature
from hetero_learnware.randomness import fix_seed
from torch.utils.data import DataLoader
from learnware.utils import allocate_cuda_idx, choose_device
from torch.optim import Adam
from loguru import logger
import matplotlib.pyplot as plt
import os
import torch
from typing import Union, Tuple
import copy
import numpy as np


class HeteroLearnwareMarket:
    def __init__(
        self,
        learnware_list: List[Learnware],
        task_type: str,
        learnware_feature_split_info: dict,
        training_args: dict,
        matching_args: dict,
        learnware_args: dict = None,
        cuda_idx: int = None,
        res_dir: str = None,
        ckpt_dir: str = None,
        seed: int = 0,
    ) -> None:
        fix_seed(seed)

        self.learnware_list = learnware_list
        self.task_type = task_type
        self.cuda_idx = allocate_cuda_idx() if cuda_idx is None else cuda_idx
        if (
            torch.cuda.is_available()
            and self.cuda_idx is not None
            and self.cuda_idx >= 0
        ):
            torch.cuda.set_device(self.cuda_idx)
        self.device = choose_device(cuda_idx=self.cuda_idx)
        if task_type == "classification":
            self.learnware_class_list = self._get_class_list_from_learnware_list()
        self.res_dir = res_dir
        os.makedirs(self.res_dir, exist_ok=True)

        self.learnware_feature_split_info = learnware_feature_split_info

        # Experiment configuration is resolved before constructing the market.
        self.training_args = copy.deepcopy(training_args)
        self.matching_args = copy.deepcopy(matching_args)

        self.subspace_dim = self.training_args["architecture"]["subspace_dim"]

        Setup = {
            "Learnware args": learnware_args,
            "Training args": self.training_args,
            "Matching args": self.matching_args,
        }
        self.exp_setup = Setup
        self.current_ckpt_dir = ckpt_dir
        os.makedirs(self.current_ckpt_dir, exist_ok=True)

    def get_exp_setup(self):
        return self.exp_setup

    def _get_class_list_from_learnware_list(self):
        self._instantiate_learnware_models()
        class_list = []
        for learnware in self.learnware_list:
            class_list.append(learnware.model.model.classes_)
        return class_list

    def _instantiate_learnware_models(self):
        for learnware in self.learnware_list:
            learnware.instantiate_model()

    def _save_all_models(self):
        for i, auto_encoder in enumerate(self.auto_encoders):
            auto_encoder.eval()
            model_path = os.path.join(self.current_ckpt_dir, f"autoencoder_{i}.pt")
            torch.save(auto_encoder.state_dict(), model_path)
        model_path = os.path.join(self.current_ckpt_dir, "system_engine.pt")
        self.system_engine.eval()
        torch.save(self.system_engine.state_dict(), model_path)

    def _get_all_ckpt_paths(self):
        autoencoder_paths = [
            os.path.join(self.current_ckpt_dir, f"autoencoder_{i}.pt")
            for i in range(len(self.auto_encoders))
        ]
        system_engine_path = os.path.join(self.current_ckpt_dir, "system_engine.pt")
        return autoencoder_paths, system_engine_path

    def _check_all_ckpts(self):
        autoencoder_paths, system_engine_path = self._get_all_ckpt_paths()
        if all([os.path.exists(path) for path in autoencoder_paths]) and os.path.exists(
            system_engine_path
        ):
            return True
        else:
            return False

    def _load_all_models(self):
        autoencoder_paths, system_engine_path = self._get_all_ckpt_paths()
        for i, auto_encoder in enumerate(self.auto_encoders):
            auto_encoder.load_state_dict(
                torch.load(autoencoder_paths[i], map_location=self.device)
            )
        self.system_engine.load_state_dict(
            torch.load(system_engine_path, map_location=self.device)
        )

    def _get_dataloaders(self):
        dataloaders = []
        for learnware in self.learnware_list:
            spec_name = self.training_args["rkme_for_training"]
            if spec_name not in {"LabeledSpecification", "LabeledSpecificationCLS"}:
                raise ValueError(f"Unsupported training specification: {spec_name}")
            labeled_spec = learnware.get_specification().get_stat_spec_by_name(
                spec_name
            )
            z = labeled_spec.get_z()
            weights = labeled_spec.get_beta()
            y = labeled_spec.get_y()
            target_prob = None
            reliability = None
            if (
                self.task_type == "classification"
                and self.training_args["supervised_loss_type"] == "robust_kl"
            ):
                target_prob = self._get_learnware_global_probabilities(learnware, z)
                if self.training_args["robust_supervised_use_reliability"]:
                    reliability = self._get_probability_reliability(target_prob)
                else:
                    reliability = np.ones(target_prob.shape[0])
            train_ds = AEDataset(
                data=z,
                target=y,
                weights=weights,
                task_type=self.task_type,
                target_prob=target_prob,
                reliability=reliability,
            )
            train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
            dataloaders.append(train_loader)
        return dataloaders

    def _get_learnware_global_probabilities(self, learnware, x):
        learnware.instantiate_model()
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        x = np.array(x)
        local_prob = learnware.predict(x)
        if torch.is_tensor(local_prob):
            local_prob = local_prob.detach().cpu().numpy()
        local_prob = np.array(local_prob)
        if local_prob.ndim == 1:
            n_classes = self._get_engine_model_output_dim()
            one_hot = np.zeros((local_prob.shape[0], n_classes))
            one_hot[np.arange(local_prob.shape[0]), local_prob.astype(int)] = 1
            local_prob = one_hot

        classes = np.array(learnware.model.model.classes_).astype(int)
        n_classes = self._get_engine_model_output_dim()
        if local_prob.shape[1] == n_classes:
            global_prob = local_prob
        else:
            if local_prob.shape[1] != len(classes):
                raise ValueError(
                    "The learnware probability dimension does not match its class list."
                )
            global_prob = np.zeros((local_prob.shape[0], n_classes))
            global_prob[:, classes] = local_prob
        global_prob = np.clip(global_prob, 1e-12, None)
        global_prob = global_prob / global_prob.sum(axis=1, keepdims=True)
        return global_prob

    def _get_probability_reliability(self, prob):
        n_classes = prob.shape[1]
        if n_classes <= 1:
            return np.ones(prob.shape[0])
        prob = np.clip(prob, 1e-12, None)
        prob = prob / prob.sum(axis=1, keepdims=True)
        entropy = -np.sum(prob * np.log(prob), axis=1)
        reliability = 1 - entropy / np.log(n_classes)
        return np.clip(reliability, 0, 1)

    def _get_autoencoders(self):
        dim_list = self.learnware_feature_split_info["dim_list"]
        autoencoders = []
        for i in range(len(dim_list)):
            autoencoder = AutoEncoder(
                input_dim=dim_list[i],
                hidden_dim=self.training_args["architecture"]["hidden_dim"],
                encoding_dim=self.subspace_dim,
            ).to(self.device)
            autoencoders.append(autoencoder)
        return autoencoders

    def _get_task_classes(self):
        if self.task_type == "classification":
            # Model labels define the output space even when hard predictions
            # (and therefore the reduced specifications) omit a class.
            classes = np.concatenate(self.learnware_class_list)
            if classes.size == 0 or not np.issubdtype(classes.dtype, np.number):
                raise ValueError("Model classes must be nonnegative integer labels.")
            if (
                not np.isfinite(classes).all()
                or (classes < 0).any()
                or (classes != np.floor(classes)).any()
            ):
                raise ValueError("Model classes must be nonnegative integer labels.")
            # Labels are used directly as column indices throughout training
            # and reuse; retain those indices when the model classes have gaps.
            return int(classes.max()) + 1
        else:
            raise ValueError(
                f"Task type {self.task_type} not supported for function: _get_task_classes"
            )

    def _get_engine_model_output_dim(self):
        if self.task_type == "classification":
            return self._get_task_classes()
        elif self.task_type == "regression":
            return 1
        else:
            raise ValueError(
                f"Task type {self.task_type} not supported for function: _get_engine_model_output_dim"
            )

    def _generate_engine_model_architecture(self):
        engine_model = TableResNet(
            input_dim=self.subspace_dim,
            hidden_dim=self.training_args["architecture"]["hidden_dim"],
            output_dim=self._get_engine_model_output_dim(),
            task_type=self.task_type,
        ).to(self.device)
        return engine_model

    def _get_all_training_elements(self):
        training_elements_all = {
            "train_loaders": self._get_dataloaders(),
            "autoencoders": self._get_autoencoders(),
        }
        return training_elements_all

    def get_device(self):
        return self.device

    def subspace_learning(self, regenerate=False):
        training_elements_all = self._get_all_training_elements()
        models = training_elements_all["autoencoders"]
        train_loaders = training_elements_all["train_loaders"]
        engine_model = self._generate_engine_model_architecture()
        self.auto_encoders = models
        self.system_engine = engine_model

        if self._check_all_ckpts() and not regenerate:
            self._load_all_models()
            logger.info(
                f"Loaded all models from checkpoint, ckpt dir:{self.current_ckpt_dir}"
            )
        else:
            logger.info("Start training.")

            paras_list = []
            for model in models:
                paras_list.extend(list(model.parameters()))
            paras_list.extend(list(engine_model.parameters()))
            optimizer = Adam(
                paras_list,
                lr=self.training_args["lr"],
                weight_decay=self.training_args["weight_decay"],
            )

            loss_history = []

            epochs = self.training_args["epochs"]
            for epoch in range(1, epochs + 1):
                epoch_loss = train_epoch_multi(
                    models=models,
                    system_engine=engine_model,
                    train_loaders=train_loaders,
                    optimizer=optimizer,
                    device=self.device,
                    task_type=self.task_type,
                    learnware_feature_split_info=self.learnware_feature_split_info,
                    loss_weights=self.training_args["loss_weights"],
                    supervised_loss_type=self.training_args["supervised_loss_type"],
                    robust_supervised_tau=self.training_args["robust_supervised_tau"],
                    robust_supervised_delta=self.training_args[
                        "robust_supervised_delta"
                    ],
                )
                loss_history.append(epoch_loss)

                if epoch % 10 == 0:
                    logger.info(
                        f"epoch {epoch}/{epochs} - loss: {loss_history[-1]:.4f}"
                    )

            self.auto_encoders = models
            self.system_engine = engine_model

            self._save_all_models()
            logger.info(
                f"Saved all models to checkpoint, ckpt dir:{self.current_ckpt_dir}"
            )

            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(loss_history)
            ax.set_xlabel("epoch")
            ax.set_ylabel("loss")
            fig.savefig(os.path.join(self.res_dir, "loss_history.png"), dpi=300)
            plt.close(fig)

        for model in self.auto_encoders:
            model.eval()
        self.system_engine.eval()

        self._generate_system_specifications()

    def _project_specification(
        self,
        raw_specification: Union[
            LabeledSpecificationCLS,
            LabeledSpecification,
        ],
        feature_blocks_assignment: list,
    ) -> SystemSpecification:
        if raw_specification.type == "LabeledSpecificationCLS":
            x = raw_specification.z
            x_torch = torch.tensor(x).to(self.device).float()
            x_embedded = self.embed(x_torch, feature_blocks_assignment)
            y = raw_specification.y
            weights = raw_specification.beta
        elif raw_specification.type == "LabeledSpecification":
            x = raw_specification.rkme.z
            x_torch = torch.tensor(x).to(self.device).float()
            x_embedded = self.embed(x_torch, feature_blocks_assignment)
            y = raw_specification.y
            weights = raw_specification.rkme.beta
        else:
            raise ValueError(f"Unsupported specification: {raw_specification.type}")
        system_spec = SystemSpecification(cuda_idx=self.cuda_idx)
        system_spec.generate_stat_spec_from_data(x_embedded, y, weights)
        return system_spec

    def embed(self, x: torch.Tensor, feature_blocks_assignment: list):
        """Encode the available feature blocks into their mean shared representation."""
        x_list = split_feature(
            X=x,
            dim_list=self.learnware_feature_split_info["dim_list"],
            feature_blocks_assignment=feature_blocks_assignment,
        )
        x_emb_list = []
        for i in feature_blocks_assignment:
            x_temp = x_list[i]
            auto_encoder = self.auto_encoders[i]
            x_temp_emb = auto_encoder.encode_features(x_temp)
            x_emb_list.append(x_temp_emb)
        x_emb_tensor = torch.stack(
            x_emb_list
        )
        mean_emb = torch.mean(
            x_emb_tensor, dim=0
        )
        return mean_emb

    def decode_block(self, x: torch.Tensor, feature_block_id: int):
        """Reconstruct one feature block from its shared representation."""
        return self.auto_encoders[feature_block_id].decode_features(x)

    def _generate_system_specifications(self):
        for i, learnware in enumerate(self.learnware_list):
            spec = learnware.get_specification()
            spec_name = self.training_args["rkme_for_training"]
            if spec_name not in {"LabeledSpecification", "LabeledSpecificationCLS"}:
                raise ValueError(f"Unsupported training specification: {spec_name}")
            labeled_spec = spec.get_stat_spec_by_name(spec_name)
            system_spec = self._project_specification(
                labeled_spec,
                self.learnware_feature_split_info["feature_block_assignments"][i],
            )
            learnware.update_stat_spec(system_spec.type, system_spec)

    def _score_learnwares(self, requirement, class_id=None):
        """Compute whole-task or class-conditional MMD in learnware order."""
        per_class = class_id is not None
        calculator = MMDDistance(
            task_type=self.task_type,
            gamma=self.matching_args["gamma"],
            cuda_idx=self.cuda_idx,
            cond_mmd_coef=0 if per_class else self.matching_args["cond_mmd_coef"],
            num_bins=0 if per_class else self.matching_args["num_bins"],
        )
        if per_class:
            requirement = self._get_class_specific_rkme(requirement, class_id)
        scores = []
        for i, learnware in enumerate(self.learnware_list):
            if per_class and class_id not in self.learnware_class_list[i]:
                scores.append(float("inf"))
                continue
            spec = learnware.get_specification().get_stat_spec_by_name(
                "SystemSpecification"
            )
            if per_class:
                spec = self._get_class_specific_rkme(spec, class_id)
                score = calculator.mmd(requirement, spec)
            else:
                score = calculator.mmd_total(requirement, spec)
            scores.append(score)
        return scores

    def _recommend_single_learnware(self, requirement):
        scores = self._score_learnwares(requirement)
        idx = scores.index(min(scores))
        return self.learnware_list[idx], idx

    def _recommend_multiple_learnware(self, requirement, k):
        scores = [
            score.detach().cpu().numpy()
            for score in self._score_learnwares(requirement)
        ]
        indices = np.argsort(scores)[:k].tolist()
        return [self.learnware_list[i] for i in indices], indices

    def _recommend_single_learnware_per_class(self, requirement, class_id):
        scores = self._score_learnwares(requirement, class_id)
        idx = scores.index(min(scores))
        if class_id not in self.learnware_class_list[idx]:
            raise ValueError(f"No learnware contains class {class_id}.")
        return self.learnware_list[idx], idx

    def _recommend_topk_learnware_per_class(self, requirement, class_id, k):
        scores = self._score_learnwares(requirement, class_id)
        eligible = [
            (float(score.detach().cpu().item()), i)
            for i, score in enumerate(scores)
            if class_id in self.learnware_class_list[i]
        ]
        if not eligible:
            raise ValueError(f"No learnware contains class {class_id}.")
        topk = sorted(eligible, key=lambda item: item[0])[:k]
        indices = [i for _, i in topk]
        return (
            [self.learnware_list[i] for i in indices],
            indices,
            [score for score, _ in topk],
        )

    def recommend(
        self,
        user_requirement: Union[
            LabeledSpecificationCLS,
            LabeledSpecification,
        ],
        feature_blocks_assignment: list,
    ) -> Tuple[Learnware, int]:
        system_requirement = self._project_specification(
            user_requirement, feature_blocks_assignment
        )
        best_learnware, best_learnware_idx = self._recommend_single_learnware(
            system_requirement
        )

        return best_learnware, best_learnware_idx

    def recommend_multiple(
        self,
        user_requirement: Union[
            LabeledSpecificationCLS,
            LabeledSpecification,
        ],
        feature_blocks_assignment: list,
        k: int = 3,
    ) -> Tuple[List[Learnware], List[int]]:
        system_requirement = self._project_specification(
            user_requirement, feature_blocks_assignment
        )
        recommend_results = self._recommend_multiple_learnware(system_requirement, k)
        return recommend_results

    # Classification methods.

    def recommend_cls(
        self, user_requirement: LabeledSpecificationCLS, feature_blocks_assignment: list
    ) -> Tuple[List[Learnware], List[int]]:
        system_requirement = self._project_specification(
            user_requirement, feature_blocks_assignment
        )
        classes = self._get_classes_from_requirement(user_requirement)
        learnware_list = []
        learnware_idx_list = []
        for class_id in classes:
            learnware, learnware_idx = self._recommend_single_learnware_per_class(
                system_requirement, class_id
            )
            learnware_list.append(learnware)
            learnware_idx_list.append(learnware_idx)
        return learnware_list, learnware_idx_list

    def recommend_cls_topk(
        self,
        user_requirement: LabeledSpecificationCLS,
        feature_blocks_assignment: list,
        k: int = 3,
    ) -> Tuple[List[List[Learnware]], List[List[int]], List[List[float]]]:
        system_requirement = self._project_specification(
            user_requirement, feature_blocks_assignment
        )
        classes = self._get_classes_from_requirement(user_requirement)
        learnware_list_per_class = []
        learnware_idx_list_per_class = []
        mmd_list_per_class = []
        for class_id in classes:
            learnwares, learnware_idxs, mmds = self._recommend_topk_learnware_per_class(
                system_requirement, class_id, k=k
            )
            learnware_list_per_class.append(learnwares)
            learnware_idx_list_per_class.append(learnware_idxs)
            mmd_list_per_class.append(mmds)
        return (
            learnware_list_per_class,
            learnware_idx_list_per_class,
            mmd_list_per_class,
        )

    # Classification utilities.

    def _get_class_specific_rkme(self, system_rkme: SystemSpecification, class_id: int):
        z = system_rkme.x.clone()
        y = system_rkme.y.clone()
        weights = system_rkme.weights.clone()
        class_specific_z = z[y == class_id]
        class_specific_y = y[y == class_id]
        class_specific_weights = weights[y == class_id]
        class_specific_rkme = SystemSpecification(cuda_idx=self.cuda_idx)
        class_specific_rkme.generate_stat_spec_from_data(
            class_specific_z, class_specific_y, class_specific_weights
        )
        return class_specific_rkme

    def _get_classes_from_requirement(self, user_requirement: LabeledSpecificationCLS):
        y = user_requirement.get_y()
        classes = np.unique(y)
        classes = np.sort(classes)
        return classes
