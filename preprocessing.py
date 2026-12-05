import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def dialog_signature(dialog):
    return tuple(
        (message["participant_index"], message["text"])
        for message in dialog
    )


def load_training_data(data_dir):
    data_dir = Path(data_dir)
    with open(data_dir / "train.json", encoding="utf-8") as file:
        train_dialogs = json.load(file)
    y_train = pd.read_csv(data_dir / "ytrain.csv")

    seen_signatures = set()
    duplicate_ids = []
    for dialog_id, dialog in train_dialogs.items():
        signature = dialog_signature(dialog)
        if signature in seen_signatures:
            duplicate_ids.append(dialog_id)
        else:
            seen_signatures.add(signature)

    unique_dialogs = {
        dialog_id: dialog
        for dialog_id, dialog in train_dialogs.items()
        if dialog_id not in duplicate_ids
    }
    unique_labels = y_train[~y_train["dialog_id"].isin(duplicate_ids)].copy()

    participants = []
    for dialog_id, dialog in unique_dialogs.items():
        for participant_index in (0, 1):
            texts = [
                message["text"]
                for message in dialog
                if message["participant_index"] == participant_index
            ]
            participants.append(
                {
                    "dialog_id": dialog_id,
                    "participant_index": participant_index,
                    "text": " ".join(texts),
                }
            )

    participants_df = pd.DataFrame(participants).merge(
        unique_labels,
        on=["dialog_id", "participant_index"],
        how="left",
        validate="one_to_one",
    )
    return unique_dialogs, unique_labels, participants_df, duplicate_ids


def split_by_dialog(participants_df, test_size=0.2, random_state=42):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    return next(splitter.split(participants_df, groups=participants_df["dialog_id"]))
