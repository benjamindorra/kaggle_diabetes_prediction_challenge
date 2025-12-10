import os
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
import mlflow


def main():
    train_data = pd.read_csv("./data/train.csv")
    test_data = pd.read_csv("./data/test.csv")
    categories = ["gender", "ethnicity", "education_level", "income_level", "smoking_status", "employment_status", "family_history_diabetes", "hypertension_history", "cardiovascular_history"]
    categories_dicts = {}
    for category in categories:
        categories_dicts[category] = train_data[category].unique()
        for value in categories_dicts[category]:
            train_data[category] = train_data[category].replace(value, list(categories_dicts[category]).index(value))
            test_data[category] = test_data[category].replace(value, list(categories_dicts[category]).index(value))
    train_data, valid_data = train_test_split(train_data, test_size=0.2, random_state=42)
    scale = True
    if scale:
        scaler = sklearn.preprocessing.StandardScaler()
        features = train_data.columns.drop("diagnosed_diabetes")
        train_data[features] = scaler.fit_transform(train_data[features])
        valid_data[features] = scaler.transform(valid_data[features])
    

    mlflow.sklearn.autolog()

    model = sklearn.neural_network.MLPClassifier(hidden_layer_sizes=(64, 64), alpha=0.03)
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

if __name__ == "__main__":
    main()
