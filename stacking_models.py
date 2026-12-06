import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from models import make_v2_model

NLL_COLUMNS = ["nll_mean", "nll_median", "nll_min", "nll_max", "nll_std", "nll_count", "nll_missing_count"]
CONTEXT_COLUMNS = ["context_nll_mean", "context_nll_median", "context_nll_std", "context_delta_mean", "context_delta_abs_mean", "context_valid_count", "context_missing_count"]
COUNT_COLUMNS = ["message_count", "possible_replies", "nll_count", "nll_missing_count", "context_valid_count", "context_missing_count"]


def make_v3_model():
    model = make_v2_model()
    preprocessor = model.named_steps["columntransformer"]
    name, transformer, columns = preprocessor.transformers[2]
    preprocessor.transformers[2] = (name, transformer, list(columns) + NLL_COLUMNS + CONTEXT_COLUMNS)
    return model


def make_catboost_model(multiclass=False):
    return CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.05, loss_function="MultiClass" if multiclass else "Logloss", verbose=False, random_seed=42, thread_count=4)


def swap_participants(frame, feature_columns):
    swapped = frame.copy()
    p0_columns = [f"p0_{column}" for column in feature_columns]
    p1_columns = [f"p1_{column}" for column in feature_columns]
    swapped[p0_columns] = frame[p1_columns].to_numpy()
    swapped[p1_columns] = frame[p0_columns].to_numpy()
    return swapped


def fit_dialog_model(frame, target, feature_columns):
    augmented_X = pd.concat([frame, swap_participants(frame, feature_columns)], ignore_index=True)
    labels = target.to_numpy()
    augmented_y = np.concatenate([labels, np.where(labels == 0, 0, 3 - labels)])
    model = make_catboost_model(multiclass=True)
    model.fit(augmented_X, augmented_y)
    return model


def predict_dialog_probabilities(model, frame, feature_columns):
    assert list(model.classes_) == [0, 1, 2]
    original = model.predict_proba(frame)
    swapped = model.predict_proba(swap_participants(frame, feature_columns))[:, [0, 2, 1]]
    return (original + swapped) / 2


def exclude_bot_bot(dialog_ids, participant_indices, probabilities):
    predictions = pd.DataFrame({"dialog_id": np.asarray(dialog_ids), "participant_index": np.asarray(participant_indices), "probability": np.asarray(probabilities), "row_order": np.arange(len(probabilities))})
    assert not predictions.duplicated(["dialog_id", "participant_index"]).any()
    pairs = predictions.pivot(index="dialog_id", columns="participant_index", values="probability")
    assert set(pairs.columns) == {0, 1} and not pairs.isna().any().any()
    p0 = pairs[0].to_numpy()
    p1 = pairs[1].to_numpy()
    denominator = 1 - p0 * p1
    assert (denominator > 0).all()
    pairs[0] = p0 * (1 - p1) / denominator
    pairs[1] = p1 * (1 - p0) / denominator
    adjusted = pairs.stack().rename("adjusted_probability").reset_index()
    return predictions.merge(adjusted, on=["dialog_id", "participant_index"], validate="one_to_one").sort_values("row_order")["adjusted_probability"].to_numpy()
