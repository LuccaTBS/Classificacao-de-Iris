"""
Funções para criar e treinar o modelo de classificação.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression


def train_logistic_regression(X_train, y_train, max_iter: int = 200) -> LogisticRegression:
    """Cria e treina o modelo de Regressão Logística para classificar as espécies."""
    model_IrisClassification = LogisticRegression(
        max_iter=max_iter
    )
    model_IrisClassification.fit(X_train, y_train)
    return model_IrisClassification


def build_coefficients_dataframe(model, feature_names) -> pd.DataFrame:
    """
    Cria um DataFrame com os coeficientes aprendidos pelo modelo
    (uma linha por classe, uma coluna por característica).
    """
    return pd.DataFrame(
        model.coef_,
        columns=feature_names,
        index=model.classes_,
    )
