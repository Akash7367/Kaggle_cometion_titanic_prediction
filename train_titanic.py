import re
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "train.csv"
TEST_PATH = BASE_DIR / "test.csv"
SUBMISSION_PATH = BASE_DIR / "submission.csv"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "Could not find train.csv or test.csv in the kaggle_titanic folder. "
            "Download them from Kaggle and place both files next to this script."
        )

    return pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)


def extract_title(name: str) -> str:
    match = re.search(r",\s*([^\.]+)\.", str(name))
    if not match:
        return "Unknown"

    title = match.group(1).strip()
    title_map = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
        "Lady": "Rare",
        "Countess": "Rare",
        "Capt": "Rare",
        "Col": "Rare",
        "Don": "Rare",
        "Dr": "Rare",
        "Major": "Rare",
        "Rev": "Rare",
        "Sir": "Rare",
        "Jonkheer": "Rare",
        "Dona": "Rare",
    }
    return title_map.get(title, title)


def extract_ticket_prefix(ticket: str) -> str:
    cleaned = re.sub(r"[\./]", "", str(ticket)).strip()
    parts = cleaned.split()
    if len(parts) <= 1:
        return "NONE"

    prefix = "".join(part for part in parts[:-1] if not part.isdigit())
    return prefix.upper() if prefix else "NONE"


def extract_surname(name: str) -> str:
    return str(name).split(",")[0].strip().upper()


def prepare_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    combined = pd.concat([train_df.copy(), test_df.copy()], sort=False).reset_index(drop=True)

    combined["Title"] = combined["Name"].apply(extract_title)
    combined["Surname"] = combined["Name"].apply(extract_surname)
    combined["Deck"] = combined["Cabin"].fillna("U").astype(str).str[0]
    combined["TicketPrefix"] = combined["Ticket"].apply(extract_ticket_prefix)

    combined["FamilySize"] = combined["SibSp"] + combined["Parch"] + 1
    combined["IsAlone"] = (combined["FamilySize"] == 1).astype(int)
    combined["FamilyType"] = pd.cut(
        combined["FamilySize"],
        bins=[0, 1, 4, 7, 20],
        labels=["Solo", "Small", "Medium", "Large"],
    ).astype(str)

    combined["TicketGroupSize"] = combined.groupby("Ticket")["Ticket"].transform("count")
    combined["Fare"] = combined["Fare"].fillna(
        combined.groupby(["Pclass", "Embarked"])["Fare"].transform("median")
    )
    combined["Fare"] = combined["Fare"].fillna(combined["Fare"].median())
    combined["FarePerPerson"] = combined["Fare"] / combined["FamilySize"]
    combined["Embarked"] = combined["Embarked"].fillna(combined["Embarked"].mode()[0])

    age_group_median = combined.groupby(["Sex", "Pclass", "Title"])["Age"].transform("median")
    combined["Age"] = combined["Age"].fillna(age_group_median)
    combined["Age"] = combined["Age"].fillna(combined.groupby(["Sex", "Pclass"])["Age"].transform("median"))
    combined["Age"] = combined["Age"].fillna(combined["Age"].median())

    combined["AgeBand"] = pd.cut(
        combined["Age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"],
        include_lowest=True,
    ).astype(str)
    combined["FareBand"] = pd.qcut(
        combined["Fare"],
        q=4,
        labels=["Low", "Medium", "High", "VeryHigh"],
        duplicates="drop",
    ).astype(str)
    combined["HasCabin"] = (combined["Deck"] != "U").astype(int)
    combined["IsChild"] = (combined["Age"] < 16).astype(int)
    combined["Mother"] = (
        (combined["Sex"] == "female")
        & (combined["Parch"] > 0)
        & (combined["Age"] > 18)
        & (~combined["Title"].isin(["Miss"]))
    ).astype(int)

    train_prepared = combined.iloc[: len(train_df)].copy()
    test_prepared = combined.iloc[len(train_df) :].copy()
    return train_prepared, test_prepared


def build_model() -> Pipeline:
    numeric_features = [
        "Age",
        "Fare",
        "Pclass",
        "SibSp",
        "Parch",
        "FamilySize",
        "TicketGroupSize",
        "FarePerPerson",
        "HasCabin",
        "IsAlone",
        "IsChild",
        "Mother",
    ]
    categorical_features = [
        "Sex",
        "Embarked",
        "Title",
        "Deck",
        "TicketPrefix",
        "AgeBand",
        "FareBand",
        "FamilyType",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    model = VotingClassifier(
        estimators=[
            (
                "lr",
                LogisticRegression(
                    max_iter=4000,
                    C=0.7,
                    solver="liblinear",
                    random_state=42,
                ),
            ),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=500,
                    max_depth=7,
                    min_samples_split=4,
                    min_samples_leaf=2,
                    random_state=42,
                ),
            ),
            (
                "et",
                ExtraTreesClassifier(
                    n_estimators=700,
                    max_depth=8,
                    min_samples_split=4,
                    min_samples_leaf=2,
                    random_state=42,
                ),
            ),
        ],
        voting="soft",
        weights=[1, 2, 3],
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def main() -> None:
    train_df, test_df = load_data()
    train_df, test_df = prepare_features(train_df, test_df)

    features = [
        "Age",
        "Fare",
        "Pclass",
        "SibSp",
        "Parch",
        "FamilySize",
        "TicketGroupSize",
        "FarePerPerson",
        "HasCabin",
        "IsAlone",
        "IsChild",
        "Mother",
        "Sex",
        "Embarked",
        "Title",
        "Deck",
        "TicketPrefix",
        "AgeBand",
        "FareBand",
        "FamilyType",
    ]
    target = "Survived"

    x = train_df[features]
    y = train_df[target]
    x_test = test_df[features]

    model = build_model()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, x, y, cv=cv, scoring="accuracy")
    print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    x_train, x_valid, y_train, y_valid = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )
    model.fit(x_train, y_train)
    valid_predictions = model.predict(x_valid)
    print(f"Validation accuracy: {accuracy_score(y_valid, valid_predictions):.4f}")

    model.fit(x, y)
    test_predictions = model.predict(x_test)

    submission_df = pd.DataFrame(
        {
            "PassengerId": test_df["PassengerId"],
            "Survived": test_predictions.astype(int),
        }
    )
    submission_df.to_csv(SUBMISSION_PATH, index=False)

    print(f"Submission file created: {SUBMISSION_PATH}")
    print("Upload submission.csv on the Kaggle Titanic competition page.")


if __name__ == "__main__":
    main()
