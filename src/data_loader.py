"""
Funções para carregar o dataset Iris e prepará-lo para o treinamento.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species",
]

FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]


def load_dataset(path: str) -> pd.DataFrame:
    """Carrega o arquivo iris.data (sem cabeçalho) nomeando as colunas."""
    df_iris = pd.read_csv(
        path,
        header=None,
        names=COLUMNS,
    )
    return df_iris


def split_feature_target(df_iris: pd.DataFrame):
    """
    Separa as features (medidas de sépala e pétala) e o target (species).

    Retorna:
        X: DataFrame com as 4 features
        y: Series com a espécie
    """
    X = df_iris[FEATURES]
    y = df_iris["species"]
    return X, y


def split_train_test(X, y, test_size: float = 0.2, random_state: int = 42):
    """
    Divide o dataset em treino e teste, mantendo a proporção das classes (stratify).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test
