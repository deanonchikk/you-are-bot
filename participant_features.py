import numpy as np
import pandas as pd


def build_participant_features(dialogs):
    records = []

    for dialog_id, dialog in dialogs.items():
        for participant_index in (0, 1):
            texts = [
                message["text"]
                for message in dialog
                if message["participant_index"] == participant_index
            ]

            total_length = sum(len(text) for text in texts)
            possible_replies = 0
            repeated_replies = 0

            for previous, current in zip(dialog, dialog[1:]):
                if (
                    current["participant_index"] == participant_index
                    and previous["participant_index"] != participant_index
                ):
                    possible_replies += 1
                    repeated_replies += current["text"] == previous["text"]

            records.append(
                {
                    "dialog_id": dialog_id,
                    "participant_index": participant_index,
                    "text": " ".join(texts),
                    "message_count": len(texts),
                    "total_length": total_length,
                    "mean_length": total_length / len(texts),
                    "possible_replies": possible_replies,
                    "echo_rate": (
                        repeated_replies / possible_replies
                        if possible_replies > 0
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(records)


def style_features(dialogs):
    records = []

    for dialog_id, dialog in dialogs.items():
        for participant_index in (0, 1):
            texts = [
                message["text"]
                for message in dialog
                if message["participant_index"] == participant_index
            ]

            letters = [
                char
                for text in texts
                for char in text
                if char.isalpha()
            ]

            records.append(
                {
                    "dialog_id": dialog_id,
                    "participant_index": participant_index,
                    "starts_upper_rate": sum(
                        text.lstrip()[:1].isupper() for text in texts
                    ) / len(texts),
                    "uppercase_letter_rate": (
                        sum(char.isupper() for char in letters) / len(letters)
                        if letters
                        else np.nan
                    ),
                    "question_rate": sum("?" in text for text in texts) / len(texts),
                    "exclamation_rate": sum("!" in text for text in texts) / len(texts),
                    "dot_rate": sum("." in text for text in texts) / len(texts),
                    "ends_with_question_rate": sum(
                        text.rstrip().endswith("?") for text in texts
                    ) / len(texts),
                    "ends_with_exclamation_rate": sum(
                        text.rstrip().endswith("!") for text in texts
                    ) / len(texts),
                    "ends_with_dot_rate": sum(
                        text.rstrip().endswith(".") for text in texts
                    ) / len(texts),
                }
            )

    return pd.DataFrame(records)
