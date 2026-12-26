# Heterogeneous Learnware With Explicit Label Exploitation

Code for **[Handling Learnwares From Heterogeneous Feature and Label Spaces With Explicit Label Exploitation](https://doi.org/10.1109/TPAMI.2026.3723272)**, Peng Tan, Zhi-Hao Tan, Hai-Tian Liu, and Zhi-Hua Zhou, IEEE TPAMI, 2026.

## Overview

A learnware pairs a trained model with a *specification* that summarizes its behavior. Users can reuse models trained with different input features or output classes.

1. **Generate specifications.** [Our_cls](src/hetero_learnware/specifications/labeled_specification_cls.py) uses a classifier's predictions to fit weighted points that capture both the overall feature distribution and the distribution within each class. [Our_unify](src/hetero_learnware/specifications/labeled_specification.py) first fits weighted points to the feature distribution, then labels them with the model's predictions. It supports classification and regression.
2. **Learn a shared subspace.** The market trains an encoder and a decoder for each feature block. The encoders map the weighted points into a shared space so the market can compare models trained on different features.
3. **Identify and reuse learnwares.** The market matches the user's task to the closest specifications using maximum mean discrepancy (MMD). When label spaces differ, it selects models separately for each user class. The decoders reconstruct the features each selected model needs.

The repository also includes robustness extensions. Datasets and pretrained models are not bundled.

## 1. Install

Use Linux with Python 3.8–3.11 and Git. Run the following commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
```

The installer fetches Learnware from [commit `1943000f`](https://github.com/Learnware-LAMDA/Learnware/commit/1943000fcba97b7f973cd8e8eae34863a92c2326).

The examples use the CPU. For GPU runs, install a compatible CUDA build of PyTorch and pass `--device cuda:0` to both `prepare` and `run`.

## 2. Prepare the data

Start with **credit-g** from the classification experiment in Table I. Follow the [TabZilla setup instructions](https://github.com/naszilla/tabzilla#datasets) in a separate environment, then run this command from its `TabZilla/` directory.

```bash
python tabzilla_data_preprocessing.py --dataset_name openml__credit-g__31
```

Check that the dataset directory contains these four files.

```text
/path/to/TabZilla/datasets/
└── openml__credit-g__31/
    ├── X.npy.gz
    ├── y.npy.gz
    ├── split_indeces.npy.gz
    └── metadata.json
```

Keep TabZilla's spelling of `split_indeces.npy.gz`.

In the [Our_cls configuration](configs/hetero_feature_classification_classwise.yaml), set only `data.root` to the parent of the dataset folders. Relative paths resolve from the YAML file's directory.

```yaml
data:
  root: /path/to/TabZilla/datasets
  # Keep the existing datasets list below this line.
```

Only credit-g needs to be downloaded for this example. The `--dataset` option selects it from the list.

## 3. Run your first experiment

Return to the repository root and reactivate the project environment.

```bash
source .venv/bin/activate

# Train the learnwares and generate their specifications.
hetero-learnware prepare --config configs/hetero_feature_classification_classwise.yaml --dataset openml__credit-g__31

# Train the shared subspace and evaluate reuse on user tasks.
hetero-learnware run --config configs/hetero_feature_classification_classwise.yaml --dataset openml__credit-g__31
```

This example trains the market for 300 epochs and evaluates each user task five times. Use the same configuration and selection options for `prepare` and `run`.

### Read the results

`run` prints the results directory. The default layout is shown below.

```text
outputs/hetero_feature_classification_classwise/<run-id>/
├── summary.csv       # Start here: mean and standard deviation per output
├── summary.json      # The same summary in JSON
├── metrics.json      # Individual task/repeat scores
├── config.json       # Resolved experiment settings
└── environment.json  # Package versions, device and seed
```

By default, repeating `run` with the same settings overwrites previous results. To keep them or use new data, choose a new `experiment.output_dir` and rerun `prepare` first.

In `summary.csv`, the `learnware` row reports accuracy for classification (higher is better) or RMSE on scaled targets for regression (lower is better). For each repeat, the code averages scores across user tasks. The `mean` and `std` columns give the mean and population standard deviation of those repeat averages.

To rebuild the automatically generated summary, replace `<run-id>` with the directory name printed by `run`.

```bash
hetero-learnware summarize --run-dir "outputs/hetero_feature_classification_classwise/<run-id>"
```

## 4. Experiments in the paper

Tables I and II cover heterogeneous feature spaces. Table IV covers heterogeneous feature and label spaces. The **Labeled samples** column gives the number of labeled examples per user task in each repeat (`task.labeled_samples`).

| Paper | Task | Method | Datasets | Labeled samples | Configuration |
| --- | --- | --- | ---: | ---: | --- |
| Table I | Classification | Our_cls | 23 | 100 | [Classwise classification](configs/hetero_feature_classification_classwise.yaml) |
| Table I | Classification | Our_unify | 23 | 100 | [Unified classification](configs/hetero_feature_classification_unified.yaml) |
| Table II | Regression | Our_unify | 7 | 100 | [Unified regression](configs/hetero_feature_regression_unified.yaml) |
| Table IV, Setting 1 | Classification | Our_cls | 7 | 100 | [Two-class learnwares](configs/hetero_feature_label_learnware_two_classes.yaml) |
| Table IV, Setting 2 | Classification | Our_cls | 7 | 50 | [All-class learnwares](configs/hetero_feature_label_learnware_all_classes.yaml) |

Prepare the datasets with TabZilla, set `data.root` in the linked YAML file, and use the exact dataset name for `--dataset`.

### Feature and label heterogeneity

- **Setting 1.** Each learnware covers two classes. Each user task requires three or more classes.
- **Setting 2.** Each learnware covers all classes. Each user task requires a smaller subset of at least two classes.

Use `--user-classes` to select a class count listed for the dataset under `user_tasks`. The following commands run Setting 1 on `openml__splice__45` with three user classes.

```bash
hetero-learnware prepare --config configs/hetero_feature_label_learnware_two_classes.yaml --dataset openml__splice__45 --user-classes 3
hetero-learnware run --config configs/hetero_feature_label_learnware_two_classes.yaml --dataset openml__splice__45 --user-classes 3
```

Results are grouped by user class count, for example `outputs/hetero_feature_label_learnware_two_classes_user3/<run-id>/`. The `learnware_prediction` row reports classwise reuse and `lw_system` reports dynamic integration with the system engine.

### Run a complete configuration

Once all listed datasets are available, omit `--dataset` and `--user-classes` to run every group in sequence.

```bash
hetero-learnware prepare --config configs/hetero_feature_label_learnware_two_classes.yaml
hetero-learnware run --config configs/hetero_feature_label_learnware_two_classes.yaml
```

## Citation

If you use this code, please cite:

> Peng Tan, Zhi-Hao Tan, Hai-Tian Liu, and Zhi-Hua Zhou. “Handling Learnwares From Heterogeneous Feature and Label Spaces With Explicit Label Exploitation.” IEEE Transactions on Pattern Analysis and Machine Intelligence, 2026. DOI: [10.1109/TPAMI.2026.3723272](https://doi.org/10.1109/TPAMI.2026.3723272).

Machine-readable citation information is in [CITATION.cff](CITATION.cff).
