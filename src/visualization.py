"""
Funções de visualização usadas na análise exploratória e na avaliação do modelo.
"""

import matplotlib.pyplot as plt
import seaborn as sns


def plot_petal_scatter(df_iris) -> None:
    """Gráfico de dispersão do comprimento x largura da pétala (sem separar espécies)."""
    plt.scatter(
        df_iris["petal_length"],
        df_iris["petal_width"]
    )

    plt.xlabel("Comprimento da pétala")
    plt.ylabel("Largura da pétala")
    plt.title("Comprimento × largura da pétala")

    plt.show()


def plot_petal_scatter_by_species(df_iris) -> None:
    """Gráfico de dispersão da pétala, com uma cor para cada espécie."""
    for species in df_iris.species.unique():
        dados = df_iris[df_iris.species == species]

        plt.scatter(
            dados["petal_length"],
            dados["petal_width"],
            label=species
        )

    plt.xlabel("Comprimento da pétala")
    plt.ylabel("Largura da pétala")
    plt.title("Distribuição das espécies pelas características da pétala")
    plt.legend()

    plt.show()


def plot_confusion_matrix(matriz) -> None:
    """Mapa de calor da matriz de confusão."""
    plt.figure(figsize=(7, 5))  # cria uma figura com a proporcao com 7 de largura e 5 de altura

    sns.heatmap(  # cria um mapa de calor da matriz
        matriz,
        annot=True,  # significa anotacao, assim os numeros aparecem dentro da celula
        fmt="d",  # mostra como os numeros sao comentados, nesse caso "d" significa digito em inteiro
        cmap="Blues",  # cor do mapa
        xticklabels=["Setosa", "Versicolor", "Virginica"],
        yticklabels=["Setosa", "Versicolor", "Virginica"]
    )

    plt.xlabel("Classe prevista")
    plt.ylabel("Classe real")
    plt.title("Matriz de Confusão — Iris")

    plt.show()


def plot_misclassified_sample(df_iris, petal_length: float, petal_width: float) -> None:
    """Dispersão da pétala por espécie, destacando a amostra classificada incorretamente."""
    plt.figure(figsize=(8, 6))

    for especie in df_iris["species"].unique():
        dados = df_iris[df_iris["species"] == especie]

        plt.scatter(
            dados["petal_length"],
            dados["petal_width"],
            label=especie
        )

    # Flor que o modelo classificou errado
    plt.scatter(
        petal_length,
        petal_width,
        marker="X",
        s=200,
        label="Flor classificada incorretamente"
    )

    plt.xlabel("Comprimento da pétala")
    plt.ylabel("Largura da pétala")
    plt.title("Distribuição das espécies e amostra classificada incorretamente")
    plt.legend()
    plt.show()


def plot_coefficients(coeficientes) -> None:
    """Gráfico de barras dos coeficientes da Logistic Regression por classe."""
    coeficientes.T.plot(kind="bar", figsize=(10, 6))

    plt.xlabel("Características")
    plt.ylabel("Coeficiente")
    plt.title("Coeficientes da Logistic Regression por classe")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.legend(title="Classe")
    plt.show()
