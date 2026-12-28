from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import pandas as pd

from src.model import CLASS_ORDER, DEFAULT_MODEL_PATH, train_and_save_model


def main():
    model, y_test, predictions = train_and_save_model()

    print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASS_ORDER,
            target_names=CLASS_ORDER,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(y_test, predictions, labels=CLASS_ORDER)
    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in CLASS_ORDER],
        columns=[f"Predicted {label}" for label in CLASS_ORDER],
    )
    print("\nConfusion Matrix (rows = actual, columns = predicted):")
    print(matrix_df)
    print(f"\nSaved model to {DEFAULT_MODEL_PATH}")


if __name__ == "__main__":
    main()
