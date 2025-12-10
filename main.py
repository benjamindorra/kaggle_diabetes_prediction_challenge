import os
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
import mlflow

def to_categorical(df, categories):
    """Convert non-numerical values into unique indices"""
    for category in categories:
        values = df[category].unique()
        for value in values:
            df[category] = df[category].replace(value, list(values).index(value))

def train_func():
    train_data = pd.read_csv("./data/train.csv")
    categories = ["gender", "ethnicity", "education_level", "income_level", "smoking_status", "employment_status", "family_history_diabetes", "hypertension_history", "cardiovascular_history"]
    train_data = to_categorical(train_data, categories)
    train_data, valid_data = train_test_split(train_data, test_size=0.2, random_state=42)
    scale = False
    if scale:
        scaler = sklearn.preprocessing.StandardScaler()
        features = train_data.columns.drop("diagnosed_diabetes")
        train_data[features] = scaler.fit_transform(train_data[features])
        valid_data[features] = scaler.transform(valid_data[features])
    
    mlflow.sklearn.autolog()

    model = sklearn.ensemble.RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=10,
        random_state=42,
    )
    model.fit(train_data.drop("diagnosed_diabetes", axis=1), train_data["diagnosed_diabetes"])
    y_score = model.predict_proba(valid_data.drop("diagnosed_diabetes", axis=1))[:, 1]
    y_pred = model.predict(valid_data.drop("diagnosed_diabetes", axis=1))
    y = valid_data["diagnosed_diabetes"]

    auc = roc_auc_score(y, y_score)
    precision = precision_score(y, y_pred)
    recall = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)
    print(cm)

    mlflow.log_metric("roc_auc", auc)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1", f1)
    
    mlflow.sklearn.log_model(model, "model")

def test_func():
    test_data = pd.read_csv("./data/test.csv")
    categories = ["gender", "ethnicity", "education_level", "income_level", "smoking_status", "employment_status", "family_history_diabetes", "hypertension_history", "cardiovascular_history"]
    to_categorical(test_data, categories)
    loaded_model = mlflow.sklearn.load_model("models:/m-af05ab46773d497aa3ecf75add46d600")
    predictions = loaded_model.predict_proba(test_data)
    print(predictions)
    output = pd.DataFrame({"id":test_data["id"].values, "diagnosed_diabetes":predictions[:,0]})
    output.to_csv("submission_file.csv", index=False)

def main():
    train = False
    test = True
    if train:
        train_func()
    if test:
        test_func()

if __name__ == "__main__":
    main()
