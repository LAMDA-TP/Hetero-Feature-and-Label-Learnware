"""Feature-heterogeneous experiment using the shared release configuration."""
from loguru import logger
from hetero_learnware.market.market import HeteroLearnwareMarket
from hetero_learnware.randomness import fix_seed
from .config import training_args, matching_args
from .prepare import benchmark as make_benchmark
from .results import write_json
from hetero_learnware.data.noise import (
    normalize_noise,
    noise_enabled,
    polluted_ratio,
    sample_polluted_ids,
)
from hetero_learnware.models.user_model import (
    build_user_model_save_path,
    train_user_model_and_predict,
)
from hetero_learnware.specifications import (
    LabeledSpecification,
    LabeledSpecificationCLS,
)
from hetero_learnware.reuse.feature import reuse_feature, average_reuse


def run_feature(c, dataset, device, paths):
    task, lw, exp = c["task"], c["learnware"], c["experiment"]
    noise = normalize_noise(lw["noise"], include_polluted_ratio=True)
    enabled = noise_enabled(noise)
    ratio = polluted_ratio(noise)
    mixed = enabled and ratio < 1.0
    benchmark = make_benchmark(c, dataset, paths, noisy=not mixed)
    noisy_benchmark = (
        make_benchmark(c, dataset, paths, noisy=True) if mixed and ratio > 0 else None
    )
    learnware_ids = benchmark.get_learnware_task_ids()
    polluted_ids = sample_polluted_ids(learnware_ids, noise) if enabled else []
    learnware_args = {
        "n_splits": task["feature_blocks"],
        "n_learnware_blocks": task["learnware_blocks"],
        "reduced_set_size": lw["reduced_set_size"],
    }
    if enabled:
        learnware_args["learnware_label_noise"] = noise
        if mixed:
            learnware_args["learnware_label_noise_polluted_ids"] = polluted_ids
    learnwares = []
    for task_id in learnware_ids:
        source = (
            noisy_benchmark
            if noisy_benchmark is not None and task_id in polluted_ids
            else benchmark
        )
        learnwares.append(
            source.get_learnware_by_id(
                task_id,
                cuda_idx=device,
            )
        )
    details = paths.run_dir / "details" / "feature" / dataset
    split_info = benchmark.get_learnware_feature_split_info()
    training = training_args(c)
    market = HeteroLearnwareMarket(
        learnware_list=learnwares,
        task_type=benchmark.get_task_type(),
        learnware_feature_split_info=split_info,
        training_args=training,
        matching_args=matching_args(c["market"]["mmd_calculator_paras"]),
        learnware_args=learnware_args,
        cuda_idx=device,
        res_dir=str(details),
        ckpt_dir=str(paths.run_dir / "checkpoints" / dataset),
        seed=exp["seed"],
    )
    market.subspace_learning(regenerate=not exp["reuse_market"])
    model_dir = paths.run_dir / "user_models" / dataset
    model_dir.mkdir(parents=True, exist_ok=True)
    user_ids = benchmark.get_user_task_ids()[task["user_blocks"]]
    values = {}
    for task_id in user_ids:
        user_task, blocks = benchmark.get_user_task_dataset_by_id(
            task_id, n_mix=task["user_blocks"]
        )
        X_train, y_train = user_task["X_train"], user_task["y_train"]
        X_test = user_task["X_test"]
        fix_seed(exp["seed"])
        task_values = {}
        for repeat in range(exp["repeats"]):
            sample = benchmark.sample_labeled_data(
                X_train,
                y_train,
                n_samples=task["labeled_samples"],
                random_state=exp["seed"] + repeat,
            )
            save_path = build_user_model_save_path(
                model_dir, task_id, task["labeled_samples"], repeat
            )
            user_prediction, user_model = train_user_model_and_predict(
                benchmark.get_task_type(),
                sample["X_train"],
                sample["y_train"],
                X_test,
                class_list=user_task["class_list"],
                save_path=save_path,
            )
            requirement = build_user_requirement(
                training["rkme_for_training"],
                X_test,
                sample["X_train"],
                sample["y_train"],
                user_model,
                lw["user_reduced_set_size"],
                cuda_idx=device,
            )
            predictions = recommend_and_reuse(
                recommend_mode="multiple"
                if c["reuse"]["strategy"] == "average"
                else "single",
                recommend_top_k=c["reuse"]["top_k"],
                hetero_market=market,
                user_requirement=requirement,
                feature_block_list=blocks,
                learnware_feature_split_info=split_info,
                benchmark=benchmark,
                X_test=X_test,
                user_prediction=user_prediction,
            )
            scores = evaluate_reuse_results(
                benchmark, user_task["y_test"], user_prediction, predictions
            )
            for name, score in scores.items():
                task_values.setdefault(name, []).append(score)
            logger.info(
                "Dataset {}, task {}, repeat {}: {}", dataset, task_id, repeat, scores
            )
        for name, scores in task_values.items():
            values.setdefault(name, []).append(scores)
    write_json(
        details / "tasks.json",
        {
            "user_task_ids": user_ids,
            "market": market.get_exp_setup(),
        },
    )
    return values


def build_user_requirement(
    rkme_for_training,
    X_test,
    X_train,
    y_train,
    user_model,
    reduced_set_size,
    cuda_idx=-1,
):
    if rkme_for_training == "LabeledSpecificationCLS":
        user_requirement = LabeledSpecificationCLS(cuda_idx=cuda_idx)
        user_requirement.generate_stat_spec_from_ssl_data(
            X_unlabel=X_test,
            X_label=X_train,
            y_label=y_train,
            reduce=True,
            K=reduced_set_size,
        )
    elif rkme_for_training == "LabeledSpecification":
        user_requirement = LabeledSpecification(cuda_idx=cuda_idx)
        user_requirement.generate_stat_spec_from_data(
            X=X_test,
            model=user_model,
            reduced_set_size=reduced_set_size,
        )
    else:
        raise ValueError(f"Unsupported rkme_for_training: {rkme_for_training}")

    return user_requirement


def recommend_and_reuse(
    recommend_mode,
    recommend_top_k,
    hetero_market,
    user_requirement,
    feature_block_list,
    learnware_feature_split_info,
    benchmark,
    X_test,
    user_prediction,
):
    if recommend_mode == "single":
        recommend_learnware, best_learnware_idx = hetero_market.recommend(
            user_requirement=user_requirement,
            feature_blocks_assignment=feature_block_list,
        )

        return reuse_feature(
            learnware=recommend_learnware,
            learnware_block_assignment=learnware_feature_split_info[
                "feature_block_assignments"
            ][best_learnware_idx],
            learnware_market=hetero_market,
            x_user=X_test,
            user_feature_block_assignment=feature_block_list,
            dim_list=learnware_feature_split_info["dim_list"],
            task_type=benchmark.get_task_type(),
            y_user=user_prediction,
        )

    if recommend_mode == "multiple":
        (
            recommend_learnware_list,
            best_learnware_idx_list,
        ) = hetero_market.recommend_multiple(
            user_requirement=user_requirement,
            feature_blocks_assignment=feature_block_list,
            k=recommend_top_k,
        )
        learnware_block_assignment_list = [
            learnware_feature_split_info["feature_block_assignments"][idx]
            for idx in best_learnware_idx_list
        ]
        return average_reuse(
            recommend_learnware_list=recommend_learnware_list,
            learnware_block_assignment_list=learnware_block_assignment_list,
            learnware_market=hetero_market,
            X_test=X_test,
            user_prediction=user_prediction,
            user_feature_block_assignment=feature_block_list,
            dim_list=learnware_feature_split_info["dim_list"],
            task_type=benchmark.get_task_type(),
        )

    raise ValueError(f"Unsupported recommend_mode: {recommend_mode}")


def evaluate_reuse_results(benchmark, y_test, user_prediction, reuse_results):
    predictions = {
        "learnware": reuse_results["y_learnware"],
        "user": user_prediction,
        "learnware_user": reuse_results["y_ensemble_with_user"],
    }
    for source, output in [("y_engine", "system"), ("y_ensemble", "learnware_system")]:
        if source in reuse_results:
            predictions[output] = reuse_results[source]
    return {
        name: benchmark.evaluate(y_test, prediction, None)
        for name, prediction in predictions.items()
    }
