from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

from features import style_selected

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE.parent / "data" / "train.csv"

train = pd.read_csv(DATA_FILE)
print("training on", train.shape[0], "passages,", train["model"].nunique(), "models")

features = FeatureUnion(
    [("char", TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=3,
                              sublinear_tf=True, lowercase=False)),
     ("style", make_pipeline(FunctionTransformer(style_selected), StandardScaler()))],
    transformer_weights={"char": 1.0, "style": 0.1},
)
model = make_pipeline(features, LinearSVC(C=0.5, class_weight="balanced"))
model.fit(train["text"], train["model"])

joblib.dump({"model": model, "classes": list(model.classes_)}, HERE / "model.joblib")
print("saved", HERE / "model.joblib")