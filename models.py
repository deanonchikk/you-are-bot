from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_NUMERIC_COLUMNS = ["message_count", "total_length", "mean_length", "possible_replies", "echo_rate"]
STYLE_COLUMNS = ["starts_upper_rate", "uppercase_letter_rate", "question_rate", "exclamation_rate", "dot_rate"]
V2_C = 6.087951913361185


def make_v2_model(c=V2_C):
    preprocessor = ColumnTransformer(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2)), "text"),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5)), "text"),
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                BASE_NUMERIC_COLUMNS + STYLE_COLUMNS,
            ),
        ]
    )
    return make_pipeline(preprocessor, LogisticRegression(C=c, max_iter=1000))
