# Projeto 2 - Classificação de Iris com Scikit-Learn

## Sobre o projeto

Este projeto classifica a **espécie de uma flor Iris** (*Iris setosa*, *Iris versicolor*
ou *Iris virginica*) a partir de quatro medidas: comprimento e largura da sépala e
comprimento e largura da pétala. É um problema de **classificação supervisionada
multiclasse**, usando o clássico dataset Iris (Fisher, 1936).

O fluxo do projeto:

1. Carregar e entender o dataset (pandas)
2. Visualizar como as espécies se distribuem pelas medidas da pétala (matplotlib)
3. Separar features (`X`) e target (`y`) e dividir em treino/teste (80/20, estratificado)
4. Treinar uma **Regressão Logística** (`LogisticRegression`)
5. Avaliar com acurácia, precisão, recall, F1 e matriz de confusão (seaborn)
6. Analisar o erro do modelo e "abrir a caixa preta" olhando os coeficientes aprendidos

## Propósito

O objetivo é aprender, na prática, como o Scikit-Learn é usado em um problema de
classificação: desde a exploração dos dados até a interpretação do que o modelo
aprendeu e de **por que ele erra**. Em vez de só olhar a acurácia, o projeto investiga
a amostra classificada incorretamente (probabilidades previstas e posição no gráfico
da pétala) e os coeficientes da regressão logística. O projeto começou como um
notebook no Google Colab e foi reorganizado em módulos para ficar mais legível e
reutilizável.

## Dataset

Os arquivos ficam em `data/` e vêm do [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris):

| Arquivo | Descrição |
|---|---|
| `iris.data` | Dataset usado no projeto: 150 amostras, 50 de cada espécie, sem cabeçalho |
| `bezdekIris.data` | Versão alternativa do dataset (com correções de duas amostras) |
| `iris.names` | Descrição oficial do dataset |
| `Index` | Índice dos arquivos do repositório |

Colunas de `iris.data`: `sepal_length`, `sepal_width`, `petal_length`, `petal_width`
(em cm) e `species`.

## Modelo e resultados

A divisão treino/teste usa `random_state=42` e `stratify=y`, mantendo a proporção das
classes: 120 amostras de treino (40 por espécie) e 30 de teste (10 por espécie).

| Métrica (conjunto de teste, média ponderada) | Valor |
|---|---|
| Acurácia | 0,967 |
| Precisão | 0,970 |
| Recall | 0,967 |
| F1 | 0,967 |

O modelo errou **1 das 30 amostras de teste**: uma flor *versicolor* (pétala 5,0 × 1,7 cm)
classificada como *virginica*, com probabilidade de ~53% para *virginica* contra ~47% para
*versicolor*. Essa flor fica na região de sobreposição entre as duas espécies no gráfico
da pétala, o que explica o erro. A *setosa* é separada com facilidade das demais.

## Estrutura do projeto

```
.
├── data/                         # Dataset Iris (UCI)
│   ├── iris.data
│   ├── bezdekIris.data
│   ├── iris.names
│   └── Index
├── notebooks/
│   └── Projeto2_Classificacao_Iris_ScikitLearn.ipynb   # Notebook original (análise completa)
├── src/
│   ├── data_loader.py            # Carregamento do dataset e divisão treino/teste
│   ├── models.py                 # Treino da Logistic Regression e tabela de coeficientes
│   ├── metrics.py                # Métricas, matriz de confusão e análise de erros
│   └── visualization.py          # Gráficos (pétalas, matriz de confusão, coeficientes)
├── main.py                       # Executa o pipeline completo (equivalente ao notebook)
├── requirements.txt
└── .gitignore
```

## Como executar

```bash
pip install -r requirements.txt
python main.py
```

O `main.py` imprime informações do dataset, as métricas, a análise do erro e os
coeficientes do modelo, e abre os gráficos. Para explorar passo a passo, abra o
notebook em `notebooks/`.

## Notas sobre a conversão do notebook Colab

O notebook original foi feito para rodar no Google Colab. Para funcionar como um
projeto local/GitHub, foram feitos apenas os ajustes estritamente necessários:

- Removida a montagem do Google Drive (`drive.mount`) e a busca de arquivos no Drive
  (`os.walk`), que só fazem sentido dentro do Colab.
- O caminho do dataset foi trocado do caminho absoluto do Google Drive para o
  caminho relativo local (`../data/iris.data` no notebook e `data/iris.data` no
  `main.py`).

Nenhuma outra lógica, comentário ou etapa da análise foi alterada.
