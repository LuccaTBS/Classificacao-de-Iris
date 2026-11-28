"""
Funções para calcular e exibir as métricas de avaliação e a análise de erros do modelo.
"""

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def evaluate_model(y_test, predictions) -> dict:
    """Calcula acurácia, precisão, recall e F1 (média ponderada)."""
    acurracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="weighted")
    recall = recall_score(y_test, predictions, average="weighted")
    f1 = f1_score(y_test, predictions, average="weighted")

    return {
        "Acurracy": acurracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def print_metrics(metrics: dict) -> None:
    """Imprime as métricas de forma legível."""
    print("Acurracy of the model:", metrics["Acurracy"])
    print("Precision of the model:", metrics["Precision"])
    print("Recall of the model:", metrics["Recall"])
    print("F1 of the model:", metrics["F1"])


def compute_confusion_matrix(y_test, predictions):
    """Calcula a matriz de confusão."""
    return confusion_matrix(y_test, predictions)


def print_sample_predictions(y_test, predictions, n: int = 10) -> None:
    """Mostra as n primeiras predições comparadas com a classe real."""
    for real, predicted in zip(y_test[:n], predictions[:n]):
        print(f"Real: {real} | Predicted: {predicted}")


def get_misclassified(X_test, y_test, predictions):
    """Retorna as amostras de teste que o modelo classificou incorretamente."""
    result = X_test.copy()

    result["real"] = y_test
    result["predicted"] = predictions

    return result[result["real"] != result["predicted"]]


def get_misclassified_probabilities(model, X_test, y_test, predictions):
    """Retorna as probabilidades previstas para as amostras classificadas incorretamente."""
    probabilities = model.predict_proba(X_test)
    return probabilities[y_test.to_numpy() != predictions]
