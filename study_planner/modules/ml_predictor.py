import os

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "merged_dataset.csv")

# FinalGrade mapping: 0=F, 1=C, 2=B, 3=A
GRADE_TO_RISK = {
    0: "High",
    1: "High",
    2: "Medium",
    3: "Low",
}


def train_model():
    df = pd.read_csv(DATA_PATH)

    # Map FinalGrade to risk.
    df["risk"] = df["FinalGrade"].map(GRADE_TO_RISK)

    features = [
        "StudyHours",
        "Attendance",
        "AssignmentCompletion",
        "Motivation",
        "StressLevel",
        "Extracurricular",
    ]

    x = df[features]
    y = df["risk"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nModel trained on {len(df)} student records")
    print(f"Model Accuracy: {accuracy * 100:.1f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    return model, features


def predict_risk(
    model,
    features,
    study_hours,
    attendance,
    assignment_completion,
    motivation,
    stress_level,
    extracurricular,
):
    input_data = pd.DataFrame([{
        "StudyHours": study_hours,
        "Attendance": attendance,
        "AssignmentCompletion": assignment_completion,
        "Motivation": motivation,
        "StressLevel": stress_level,
        "Extracurricular": extracurricular,
    }])

    risk = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    classes = model.classes_
    proba_dict = {
        cls: round(float(probability) * 100, 1)
        for cls, probability in zip(classes, probabilities)
    }

    return risk, proba_dict
