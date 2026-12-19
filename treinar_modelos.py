# ETAPA 1: IMPORTACAO DAS BIBLIOTECAS

from pathlib import Path
import unicodedata
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# ETAPA 2: CONFIGURACOES DO PROJETO

BASE_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42
N_ESTIMATORS = 300


# ETAPA 3: PRE-PROCESSAMENTO DOS TEXTOS

def normalizar_texto(texto):
    """Normaliza caracteres, letras e espacos."""

    texto = unicodedata.normalize("NFC", texto)
    texto = texto.lower()

    return " ".join(texto.split())


# ETAPA 4: CRIACAO DO PIPELINE

def criar_modelo():
    """Cria um pipeline de TF-IDF e Random Forest."""

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents=None
            )
        ),
        (
            "classificador",
            RandomForestClassifier(
                n_estimators=N_ESTIMATORS,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])


# ETAPA 5: TREINAMENTO DOS MODELOS

def treinar_experimento(arquivo, nome):

    print("\n" + "=" * 65)
    print(nome)
    print("=" * 65)

    # Carrega o dataset sem modificar o arquivo original
    df = pd.read_csv(BASE_DIR / arquivo)

    # Padroniza o nome da coluna responsavel
    df = df.rename(columns={
        "respons\u00e1vel": "responsavel"
    })

    # Normaliza as descricoes
    df["texto"] = df["texto"].apply(normalizar_texto)

    # Divide os dados em treinamento e teste
    treino, teste = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=df["responsavel"]
    )

    # Separa os textos e as respostas esperadas
    X_train = treino["texto"]
    X_test = teste["texto"]

    y_train_categoria = treino["categoria"]
    y_train_responsavel = treino["responsavel"]

    # Cria dois modelos independentes
    modelo_categoria = criar_modelo()
    modelo_responsavel = criar_modelo()

    print("\n=== DIMENSOES ===")
    print(f"Treinamento: {len(X_train)}")
    print(f"Teste: {len(X_test)}")

    # Treina o primeiro modelo
    print("\nTreinando modelo de categorias...")

    modelo_categoria.fit(
        X_train,
        y_train_categoria
    )

    print("Modelo de categorias treinado!")

    # Treina o segundo modelo
    print("\nTreinando modelo de responsaveis...")

    modelo_responsavel.fit(
        X_train,
        y_train_responsavel
    )

    print("Modelo de responsaveis treinado!")

    # Recupera os classificadores treinados
    rf_categoria = modelo_categoria.named_steps[
        "classificador"
    ]

    rf_responsavel = modelo_responsavel.named_steps[
        "classificador"
    ]

    # Recupera os vocabularios aprendidos
    vocab_categoria = modelo_categoria.named_steps[
        "tfidf"
    ].get_feature_names_out()

    vocab_responsavel = modelo_responsavel.named_steps[
        "tfidf"
    ].get_feature_names_out()

    print("\n=== VALIDACAO DOS MODELOS ===")

    print("Categorias aprendidas:")
    print(rf_categoria.classes_)

    print("\nResponsaveis aprendidos:")
    print(rf_responsavel.classes_)

    print("\nQuantidade de arvores:")
    print(f"Categoria: {len(rf_categoria.estimators_)}")
    print(f"Responsavel: {len(rf_responsavel.estimators_)}")

    print("\nCaracteristicas aprendidas:")
    print(f"Categoria: {len(vocab_categoria)}")
    print(f"Responsavel: {len(vocab_responsavel)}")

    # Verifica a consistencia dos modelos
    assert len(rf_categoria.classes_) == 4
    assert len(rf_responsavel.classes_) == 5

    assert len(rf_categoria.estimators_) == N_ESTIMATORS
    assert len(rf_responsavel.estimators_) == N_ESTIMATORS

    assert list(vocab_categoria) == list(vocab_responsavel)

    assert (
        rf_categoria.n_features_in_ ==
        rf_responsavel.n_features_in_
    )

    print("\nModelos validados: True")
    print("Vocabularios identicos: True")

    # Retorna os modelos e os dados para avaliacao futura
    return modelo_categoria, modelo_responsavel, teste


# ETAPA 6: EXECUCAO DOS EXPERIMENTOS

def main():

    # Experimento A: dataset com duplicidades
    resultado_a = treinar_experimento(
        "dataset_chamados_com_responsavel.csv",
        "EXPERIMENTO A - DATASET ORIGINAL"
    )

    # Experimento B: dataset sem duplicidades
    resultado_b = treinar_experimento(
        "dataset_chamados_tratado.csv",
        "EXPERIMENTO B - DATASET TRATADO"
    )

    print("\n" + "=" * 65)
    print("TREINAMENTO CONCLUIDO COM SUCESSO!")
    print("Total de modelos treinados: 4")
    print("Nenhum modelo existente foi sobrescrito.")
    print("Modelos ainda nao foram salvos em disco.")


# Executa o treinamento somente quando chamado diretamente
if __name__ == "__main__":
    main()
