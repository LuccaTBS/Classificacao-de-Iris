"""
Pipeline de classificação: identifica a espécie de uma flor Iris
(setosa, versicolor ou virginica) a partir das medidas de sépala e pétala.

Modelo utilizado: Regressão Logística (Logistic Regression)

Execução:
    python main.py
"""

from src.data_loader import load_dataset, split_feature_target, split_train_test
from src.models import train_logistic_regression, build_coefficients_dataframe
from src.metrics import (
    evaluate_model,
    print_metrics,
    compute_confusion_matrix,
    print_sample_predictions,
    get_misclassified,
    get_misclassified_probabilities,
)
from src.visualization import (
    plot_petal_scatter,
    plot_petal_scatter_by_species,
    plot_confusion_matrix,
    plot_misclassified_sample,
    plot_coefficients,
)

DATA_PATH = "data/iris.data"


def main():
    # --- Entendendo o dataset ---
    df_iris = load_dataset(DATA_PATH)
    print(df_iris.head(10))
    print(df_iris.shape)
    print(df_iris.info())
    print(df_iris.describe())
    print(df_iris.species.value_counts())

    plot_petal_scatter(df_iris)
    plot_petal_scatter_by_species(df_iris)

    # --- Estatísticas por espécie de Iris ---
    print(df_iris.groupby("species").mean(numeric_only=True))

    # --- Preparando dataset para treinamento do modelo ---
    X, y = split_feature_target(df_iris)
    print("X:")
    print(X.head())
    print("\ny:")
    print(y.head())

    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2, random_state=42)
    print("Treinamento:")
    print(y_train.value_counts())
    print("\nTeste:")
    print(y_test.value_counts())

    # --- Carregando e Treinando o modelo ---
    model_IrisClassification = train_logistic_regression(X_train, y_train, max_iter=200)

    predictions = model_IrisClassification.predict(X_test)
    print_sample_predictions(y_test, predictions, n=10)

    # --- Métricas do modelo ---
    metrics = evaluate_model(y_test, predictions)
    print_metrics(metrics)

    matriz = compute_confusion_matrix(y_test, predictions)
    plot_confusion_matrix(matriz)

    # --- Analisando o erro do modelo ---
    print(df_iris.groupby("species").mean(numeric_only=True))

    print(get_misclassified(X_test, y_test, predictions))

    print(model_IrisClassification.classes_)
    print(get_misclassified_probabilities(model_IrisClassification, X_test, y_test, predictions))

    # Flor que o modelo classificou errado (petal_length=5.0, petal_width=1.7)
    plot_misclassified_sample(df_iris, petal_length=5.0, petal_width=1.7)

    # --- Abrindo a "Caixa Preta" do Logistic Regressor ---
    print(model_IrisClassification.classes_)
    print(model_IrisClassification.coef_)

    coeficientes = build_coefficients_dataframe(
        model_IrisClassification, X.columns
    )
    print(coeficientes)
    plot_coefficients(coeficientes)


if __name__ == "__main__":
    main()
