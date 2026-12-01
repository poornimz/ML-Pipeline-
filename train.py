from pathlib import Path
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train() -> None:
    data = fetch_california_housing()
    X, y = data.data, data.target  # target is median house value in $100,000s

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    print(f"R2:  {r2_score(y_test, preds):.4f}")
    print(f"MAE: {mean_absolute_error(y_test, preds):.4f} ($100k units)")

    model_dir = Path("model")
    model_dir.mkdir(exist_ok=True)
    joblib.dump(pipeline, model_dir / "model.joblib")
    print("Saved model to model/model.joblib")


if __name__ == "__main__":
    train()