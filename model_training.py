import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

def load_data(path="cleaned_insurance.csv"):
    return pd.read_csv(path)

def split_data(df):
    X = df.drop("charges", axis=1)
    y = df["charges"]

    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_models(X_train, y_train):
    lin_model = LinearRegression()
    tree_model = DecisionTreeRegressor(random_state=42)

    lin_model.fit(X_train, y_train)
    tree_model.fit(X_train, y_train)

    return lin_model, tree_model

def evaluate_model(model, X_test, y_test, name="Model"):
    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"{name} MSE: {mse:.2f}")
    print(f"{name} R^2: {r2:.2f}")
    print("-" * 40)

def save_models(lin_model, tree_model):
    os.makedirs("models", exist_ok=True)

    joblib.dump(lin_model, "models/linear_model.pkl")
    joblib.dump(tree_model, "models/tree_model.pkl")

    print("Models saved in /models folder")

def main():
    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)

    lin_model, tree_model = train_models(X_train, y_train)

    print("\nModel Performance:")
    evaluate_model(lin_model, X_test, y_test, "Linear Regression")
    evaluate_model(tree_model, X_test, y_test, "Decision Tree")

    save_models(lin_model, tree_model)

if __name__ == "__main__":
    main()