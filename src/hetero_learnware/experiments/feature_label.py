"""Feature-and-label heterogeneous market training and user evaluation."""
import numpy as np
from typing import Dict, Any
from hetero_learnware.data.feature_label import LearnwareBenchmarkCLS
from hetero_learnware.randomness import fix_seed
from hetero_learnware.market.market import HeteroLearnwareMarket
from hetero_learnware.specifications import LabeledSpecificationCLS
from hetero_learnware.reuse.classwise import LearnwareReuseCLS, LearnwareReuseCLSTopK

from .config import training_args, matching_args
from .prepare import benchmark as make_benchmark
from .results import write_json


def run_feature_label(c, dataset, device, paths):
    t, lw = c["task"], c["learnware"]
    b = make_benchmark(c, dataset, paths)
    b.set_user_task_paras(
        n_feature_blocks_user=t["user_blocks"], n_class_user=t["user_classes"]
    )
    learnwares = [
        b.get_learnware_by_id(i, cuda_idx=device) for i in b.get_learnware_task_ids()
    ]
    market = HeteroLearnwareMarket(
        learnwares,
        "classification",
        b.get_learnware_feature_split_info(),
        training_args=training_args(c),
        matching_args=matching_args(),
        cuda_idx=device,
        seed=c["experiment"]["seed"],
        res_dir=str(paths.run_dir / "details" / dataset),
        ckpt_dir=str(paths.run_dir / "checkpoints" / dataset),
        learnware_args=b.get_learnware_label_noise_setup()
        if lw["noise"]["type"] != "none"
        else None,
    )
    market.subspace_learning(regenerate=not c["experiment"]["reuse_market"])
    runner = FeatureLabelExperiment(
        device,
        strategy=c["reuse"]["strategy"],
        top_k=c["reuse"]["top_k"],
        seed=c["experiment"]["seed"],
    )
    user_config = {
        "n_feature_blocks_user": t["user_blocks"],
        "n_class_user": t["user_classes"],
        "n_sample_labeled_data": t["labeled_samples"],
        "user_reduced_set_size": lw["user_reduced_set_size"],
        "n_repeated": c["experiment"]["repeats"],
    }
    values = runner.evaluate(b, market, user_config)
    write_json(
        paths.run_dir / "details" / dataset / "tasks.json",
        {
            "user_task_ids": b.get_user_task_ids(),
            "user_config": user_config,
            "market": market.get_exp_setup(),
        },
    )
    return values


class FeatureLabelExperiment:
    def __init__(
        self,
        cuda_idx=-1,
        strategy="classwise",
        top_k=3,
        seed=0,
    ):
        self.cuda_idx = cuda_idx
        self.strategy = strategy
        self.top_k = top_k
        self.seed = seed

    def evaluate(
        self,
        benchmark: LearnwareBenchmarkCLS,
        hetero_market: HeteroLearnwareMarket,
        config: dict,
    ) -> Dict[str, np.ndarray]:
        """Evaluate all user tasks."""
        user_performance_dict = {}

        for user_task_id in benchmark.get_user_task_ids():
            task_performances = self._evaluate_single_task(
                benchmark, hetero_market, user_task_id, config
            )
            if len(user_performance_dict) == 0:
                user_performance_dict = {key: [] for key in task_performances.keys()}
            for key, value in task_performances.items():
                user_performance_dict[key].append(value)
        user_performance_dict = {
            key: np.array(value) for key, value in user_performance_dict.items()
        }

        return user_performance_dict

    def _evaluate_single_task(
        self,
        benchmark: LearnwareBenchmarkCLS,
        hetero_market: HeteroLearnwareMarket,
        user_task_id: int,
        config: dict,
    ) -> Dict[str, np.ndarray]:
        """Evaluate a single user task."""
        user_task = benchmark.get_user_task_by_id(user_task_id)
        X_train_list, y_train_list = self._prepare_training_data(
            benchmark, user_task, config
        )

        performances = {}
        for X_train, y_train in zip(X_train_list, y_train_list):
            single_performances = self._run_single_experiment(
                hetero_market, benchmark, user_task, X_train, y_train, config
            )
            if len(performances) == 0:
                performances = {key: [] for key in single_performances.keys()}
            for key, value in single_performances.items():
                performances[key].append(value)
        performances = {key: np.array(value) for key, value in performances.items()}

        return performances

    def _run_single_experiment(
        self,
        hetero_market: HeteroLearnwareMarket,
        benchmark: LearnwareBenchmarkCLS,
        user_task: Dict[str, Any],
        X_train: np.ndarray,
        y_train: np.ndarray,
        config: dict,
    ) -> Dict[str, float]:
        """Run a single experiment."""
        user_requirement = LabeledSpecificationCLS(cuda_idx=self.cuda_idx)
        user_requirement.generate_stat_spec_from_ssl_data(
            X_unlabel=user_task["X_test"],
            X_label=X_train,
            y_label=y_train,
            K=config["user_reduced_set_size"],
        )

        if self.strategy == "classwise":
            learnware_list, learnware_idx_list = hetero_market.recommend_cls(
                user_requirement=user_requirement,
                feature_blocks_assignment=user_task["feature_block_assignment"],
            )

            learnware_feature_split_info = benchmark.get_learnware_feature_split_info()
            learnware_block_assignment_list = [
                learnware_feature_split_info["feature_block_assignments"][idx]
                for idx in learnware_idx_list
            ]

            reuser = LearnwareReuseCLS(
                learnware_list=learnware_list,
                learnware_block_assignment_list=learnware_block_assignment_list,
                learnware_market=hetero_market,
            )

        elif self.strategy == "classwise_topk":
            (
                learnware_list_per_class,
                learnware_idx_list_per_class,
                mmd_list_per_class,
            ) = hetero_market.recommend_cls_topk(
                user_requirement=user_requirement,
                feature_blocks_assignment=user_task["feature_block_assignment"],
                k=self.top_k,
            )

            learnware_feature_split_info = benchmark.get_learnware_feature_split_info()
            learnware_block_assignment_list_per_class = [
                [
                    learnware_feature_split_info["feature_block_assignments"][idx]
                    for idx in learnware_idx_list
                ]
                for learnware_idx_list in learnware_idx_list_per_class
            ]

            reuser = LearnwareReuseCLSTopK(
                learnware_list_per_class=learnware_list_per_class,
                learnware_block_assignment_list_per_class=learnware_block_assignment_list_per_class,
                mmd_list_per_class=mmd_list_per_class,
                learnware_market=hetero_market,
            )

        else:
            raise ValueError(f"Unsupported reuse strategy: {self.strategy}")
        reuser.fit(
            user_requirement=user_requirement,
            user_feature_block_assignment=user_task["feature_block_assignment"],
            dim_list=learnware_feature_split_info["dim_list"],
            class_list=user_task["class_list"],
        )

        results, _ = reuser.predict(
            x_user=user_task["X_test"],
        )

        performances = {}
        for key, value in results.items():
            performance = benchmark.evaluate(
                user_task["y_test"],
                value,
                user_task["class_list"],
            )
            performances[key] = performance

        return performances

    def _prepare_training_data(
        self, benchmark: LearnwareBenchmarkCLS, user_task: dict, config: dict
    ) -> tuple:
        """Prepare the training data."""
        fix_seed(self.seed)
        X_train_list, y_train_list = [], []

        for repeat_idx in range(config["n_repeated"]):
            sample_res = benchmark.sample_labeled_data(
                user_task["X_train"],
                user_task["y_train"],
                n_samples=config["n_sample_labeled_data"],
                random_state=self.seed + repeat_idx,
            )
            X_train_list.append(sample_res["X_train"])
            y_train_list.append(sample_res["y_train"])

        return X_train_list, y_train_list
