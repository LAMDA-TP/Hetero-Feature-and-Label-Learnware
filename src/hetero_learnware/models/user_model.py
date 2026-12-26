"""User-side models used to build requirements and combine predictions."""
import os
import pickle
import numpy as np
from loguru import logger
from sklearn.dummy import DummyClassifier, DummyRegressor
from .lgbm import train_lgb_model


def build_user_model_save_path(
    self_training_model_dir, user_task_id, sample_size, repeat_idx
):
    return os.path.join(
        self_training_model_dir,
        f"{user_task_id}_{sample_size}_{repeat_idx}.pkl",
    )


def train_user_model_and_predict(
    task_type,
    X_train,
    y_train,
    X_test,
    *,
    class_list,
    save_path,
):
    """Predict in the task's class order, even when the training sample omits classes."""
    is_single_class = len(np.unique(y_train)) == 1

    if is_single_class:
        logger.info("Only one distinct value in y_train. Using a constant predictor.")
        if task_type == "classification":
            user_model = DummyClassifier(strategy="constant", constant=y_train[0])
            user_model.fit(X_train, y_train)
            user_model.classes_ = np.array([y_train[0]])
        else:
            user_model = DummyRegressor(strategy="constant", constant=y_train[0])
            user_model.fit(X_train, y_train)

        if not os.path.exists(save_path):
            with open(save_path, "wb") as f:
                pickle.dump(user_model, f)
    else:
        user_model = train_lgb_model(
            X_train,
            y_train,
            task_type=task_type,
            save_path=save_path,
            regenerate=False,
        )

    if task_type == "classification":
        user_prediction = complete_y_user(
            user_model.predict_proba(X_test), user_model.classes_, class_list
        )
    else:
        user_prediction = user_model.predict(X_test)

    return user_prediction, user_model


def complete_y_user(y_user, model_classes, all_classes):
    """Align probability columns to the task, leaving unseen classes at zero."""
    all_classes = list(all_classes)
    y_user_complete = np.zeros((y_user.shape[0], len(all_classes)))
    for i, model_class in enumerate(model_classes):
        y_user_complete[:, all_classes.index(model_class)] = y_user[:, i]
    return y_user_complete
