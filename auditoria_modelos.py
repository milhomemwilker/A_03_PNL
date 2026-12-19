# AUDITORIA DOS MODELOS DE TRIAGEM DE CHAMADOS
# Projeto de Processamento de Linguagem Natural - SENAI

# ETAPA 1: IMPORTACAO DAS BIBLIOTECAS

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score
)

from treinar_modelos import (
    BASE_DIR,
    RANDOM_STATE,
    normalizar_texto,
    criar_modelo,
    treinar_experimento
)


# ETAPA 2: CONFIGURACOES DA AUDITORIA

RESULTADOS = BASE_DIR / "resultados"

DATASET_ORIGINAL = "dataset_chamados_com_responsavel.csv"
DATASET_TRATADO = "dataset_chamados_tratado.csv"

ARQUIVOS_PROTEGIDOS = [
    "dataset_chamados.csv",
    DATASET_ORIGINAL,
    DATASET_TRATADO,
    "model-creator.py",
    "modelo_chamados.pkl",
    "app_ui.py",
    "treinar_modelos.py",
    "requirements.txt",
    ".gitignore",
    "auditoria_modelos.py",
    "resultados/teste_matriz_confusao.png"
]

# Relacao observada no dataset entre profissional e categoria
MAPA_RESPONSAVEIS = {
    "Ana Souza": "Acesso",
    "Bruno Lima": "Hardware",
    "Carla Mendes": "Infraestrutura",
    "Diego Santos": "Software",
    "Eduardo Costa": "Software"
}

ARQUIVOS_SAIDA = [
    "matriz_categoria_original.png",
    "matriz_responsavel_original.png",
    "matriz_categoria_tratado.png",
    "matriz_responsavel_tratado.png",
    "matriz_categoria_ineditos.png",
    "matriz_responsavel_ineditos.png",
    "comparacao_acuracias.png",
    "validacao_cruzada.png",
    "relatorio_metricas.csv",
    "testes_ineditos.csv",
    "validacao_cruzada.csv",
    "relatorio_auditoria.txt"
]


# ETAPA 3: VERIFICACAO DE INTEGRIDADE

def verificar_integridade():
    """Calcula o SHA256 dos arquivos protegidos."""

    hashes = {}

    for nome in ARQUIVOS_PROTEGIDOS:

        arquivo = BASE_DIR / nome

        if not arquivo.is_file():
            raise FileNotFoundError(arquivo)

        hashes[nome] = hashlib.sha256(
            arquivo.read_bytes()
        ).hexdigest()

    return hashes


def verificar_saidas():
    """Evita sobrescrever resultados existentes."""

    RESULTADOS.mkdir(parents=True, exist_ok=True)

    for nome in ARQUIVOS_SAIDA:

        arquivo = RESULTADOS / nome

        if arquivo.exists():
            raise FileExistsError(arquivo)


# ETAPA 4: CARREGAMENTO DOS DADOS

def carregar_dataset(nome):
    """Carrega e normaliza os textos."""

    df = pd.read_csv(BASE_DIR / nome)

    df = df.rename(columns={
        "respons\u00e1vel": "responsavel"
    })

    df["texto"] = df["texto"].apply(
        normalizar_texto
    )

    return df


# ETAPA 5: MATRIZES DE CONFUSAO

def gerar_matriz_confusao(
    real,
    previsto,
    classes,
    titulo,
    arquivo
):
    """Compara visualmente classes reais e previstas."""

    matriz = confusion_matrix(
        real,
        previsto,
        labels=classes
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax
    )

    ax.set_title(titulo)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")

    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)

    fig.tight_layout()

    fig.savefig(
        RESULTADOS / arquivo,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ETAPA 6: AVALIACAO DOS MODELOS

def avaliar_modelos(
    modelo_categoria,
    modelo_responsavel,
    teste,
    nome,
    metricas,
    relatorio
):
    """Calcula metricas dos dois classificadores."""

    X_test = teste["texto"]

    resultados = teste.copy().reset_index(drop=True)

    modelos = {
        "categoria": modelo_categoria,
        "responsavel": modelo_responsavel
    }

    print(f"\n=== AVALIACAO: {nome.upper()} ===")

    for alvo, modelo in modelos.items():

        real = teste[alvo]

        # Predict retorna a classe prevista pelo modelo
        previsto = modelo.predict(X_test)

        # Predict_proba retorna as probabilidades estimadas
        probabilidades = modelo.predict_proba(
            X_test
        ).max(axis=1)

        classes = modelo.classes_

        acuracia = accuracy_score(real, previsto)

        # Media macro atribui o mesmo peso a cada classe
        precisao, recall, f1, _ = (
            precision_recall_fscore_support(
                real,
                previsto,
                average="macro",
                zero_division=0
            )
        )

        metricas.append({
            "experimento": nome,
            "modelo": alvo,
            "amostras": len(teste),
            "acuracia": acuracia,
            "precisao_macro": precisao,
            "recall_macro": recall,
            "f1_macro": f1
        })

        resultados[f"{alvo}_previsto"] = previsto

        resultados[f"prob_{alvo}"] = probabilidades

        resultados[f"acerto_{alvo}"] = (
            resultados[alvo] ==
            resultados[f"{alvo}_previsto"]
        )

        texto_relatorio = classification_report(
            real,
            previsto,
            labels=classes,
            digits=4,
            zero_division=0
        )

        relatorio.append(
            f"\n=== {nome.upper()} - {alvo.upper()} ==="
        )

        relatorio.append(texto_relatorio)

        print(f"{alvo}: {acuracia:.2%}")

        gerar_matriz_confusao(
            real,
            previsto,
            classes,
            f"Matriz de confusao - {alvo} - {nome}",
            f"matriz_{alvo}_{nome}.png"
        )

    # Acerto conjunto exige as duas previsoes corretas
    resultados["acerto_conjunto"] = (
        resultados["acerto_categoria"] &
        resultados["acerto_responsavel"]
    )

    # Verifica se as previsoes sao compativeis
    resultados["previsao_coerente"] = (
        resultados["responsavel_previsto"].map(
            MAPA_RESPONSAVEIS
        ) == resultados["categoria_previsto"]
    )

    acerto_conjunto = resultados[
        "acerto_conjunto"
    ].mean()

    incoerencias = int(
        (~resultados["previsao_coerente"]).sum()
    )

    metricas.append({
        "experimento": nome,
        "modelo": "conjunto",
        "amostras": len(teste),
        "acuracia": acerto_conjunto,
        "precisao_macro": np.nan,
        "recall_macro": np.nan,
        "f1_macro": np.nan
    })

    print(f"Acerto conjunto: {acerto_conjunto:.2%}")
    print(f"Previsoes incoerentes: {incoerencias}")

    relatorio.append(
        f"Acerto conjunto: {acerto_conjunto:.2%}"
    )

    relatorio.append(
        f"Previsoes incoerentes: {incoerencias}"
    )

    return resultados


# ETAPA 7: VALIDACAO CRUZADA

def executar_validacao_cruzada(df, relatorio):
    """Avalia os modelos em cinco divisoes dos dados."""

    X = df["texto"]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Utiliza as mesmas divisoes para os dois modelos
    divisoes = list(
        cv.split(X, df["responsavel"])
    )

    # Verifica se existem textos repetidos entre treino e teste
    for treino, teste in divisoes:

        textos_treino = set(X.iloc[treino])
        textos_teste = set(X.iloc[teste])

        assert not textos_treino.intersection(
            textos_teste
        )

        for alvo in ["categoria", "responsavel"]:

            assert (
                set(df[alvo].iloc[treino]) ==
                set(df[alvo])
            )

            assert (
                set(df[alvo].iloc[teste]) ==
                set(df[alvo])
            )

    resultados = pd.DataFrame({
        "fold": range(1, 6),
        "amostras_treino": [
            len(treino) for treino, teste in divisoes
        ],
        "amostras_teste": [
            len(teste) for treino, teste in divisoes
        ]
    })

    print("\n=== VALIDACAO CRUZADA ===")

    for alvo in ["categoria", "responsavel"]:

        scores = cross_val_score(
            criar_modelo(),
            X,
            df[alvo],
            cv=divisoes,
            scoring="accuracy",
            n_jobs=1,
            error_score="raise"
        )

        resultados[alvo] = scores

        media = scores.mean()
        desvio = scores.std()

        print(f"\nModelo: {alvo}")
        print(f"Scores: {scores}")
        print(f"Media: {media:.2%}")
        print(f"Desvio padrao: {desvio:.2%}")

        relatorio.append(
            f"\nValidacao cruzada - {alvo}"
        )

        relatorio.append(f"Scores: {scores}")
        relatorio.append(f"Media: {media:.4f}")
        relatorio.append(f"Desvio: {desvio:.4f}")

    return resultados


# ETAPA 8: TESTES COM CHAMADOS INEDITOS

def testar_chamados_ineditos(
    modelo_categoria,
    modelo_responsavel,
    df_tratado,
    metricas,
    relatorio
):
    """Avalia descricoes simuladas fora do dataset."""

    chamados = [
        (
            "Usuario nao consegue autenticar no Active Directory",
            "Acesso", "Ana Souza"
        ),
        (
            "Conta de email bloqueada apos tentativas de login",
            "Acesso", "Ana Souza"
        ),
        (
            "Colaborador precisa de permissao administrativa no Jira",
            "Acesso", "Ana Souza"
        ),
        (
            "Falha na autenticacao MFA da VPN",
            "Acesso", "Ana Souza"
        ),
        (
            "Notebook desliga sozinho por excesso de temperatura",
            "Hardware", "Bruno Lima"
        ),
        (
            "Monitor apresenta imagem piscando",
            "Hardware", "Bruno Lima"
        ),
        (
            "Impressora nao reconhece o cartucho",
            "Hardware", "Bruno Lima"
        ),
        (
            "Mouse USB deixou de funcionar",
            "Hardware", "Bruno Lima"
        ),
        (
            "Servidor Linux apresenta consumo elevado de CPU",
            "Infraestrutura", "Carla Mendes"
        ),
        (
            "Rede Wi-Fi apresenta perda de pacotes",
            "Infraestrutura", "Carla Mendes"
        ),
        (
            "Servidor Nginx nao responde as requisicoes",
            "Infraestrutura", "Carla Mendes"
        ),
        (
            "Falha de comunicacao entre VLANs no firewall",
            "Infraestrutura", "Carla Mendes"
        ),
        (
            "Docker Desktop nao consegue iniciar",
            "Software", "Diego Santos"
        ),
        (
            "VS Code apresenta falha ao carregar extensoes",
            "Software", "Diego Santos"
        ),
        (
            "Preciso instalar uma nova versao do Docker Desktop",
            "Software", "Diego Santos"
        ),
        (
            "VS Code encerra durante a execucao do programa",
            "Software", "Diego Santos"
        ),
        (
            "Microsoft Teams trava durante uma reuniao",
            "Software", "Eduardo Costa"
        ),
        (
            "Excel apresenta erro ao abrir planilhas",
            "Software", "Eduardo Costa"
        ),
        (
            "Photoshop apresenta problema de ativacao",
            "Software", "Eduardo Costa"
        ),
        (
            "Necessario atualizar o Microsoft Teams",
            "Software", "Eduardo Costa"
        )
    ]

    df = pd.DataFrame(
        chamados,
        columns=[
            "texto",
            "categoria",
            "responsavel"
        ]
    )

    df["texto"] = df["texto"].apply(
        normalizar_texto
    )

    # Confirma que os chamados nao existem no dataset
    assert df["texto"].is_unique

    assert not set(df["texto"]).intersection(
        set(df_tratado["texto"])
    )

    assert len(df) == 20

    resultados = avaliar_modelos(
        modelo_categoria,
        modelo_responsavel,
        df,
        "ineditos",
        metricas,
        relatorio
    )

    resultados = resultados.rename(columns={
        "categoria": "categoria_real",
        "responsavel": "responsavel_real"
    })

    return resultados


# ETAPA 9: GRAFICOS COMPARATIVOS

def gerar_graficos(metricas, cv):
    """Compara o desempenho dos classificadores."""

    nomes = [
        "original",
        "tratado",
        "validacao cruzada",
        "ineditos"
    ]

    valores = {
        "categoria": [],
        "responsavel": []
    }

    for alvo in valores:

        for nome in nomes:

            if nome == "validacao cruzada":

                valor = cv[alvo].mean()

            else:

                filtro = metricas[
                    (metricas["experimento"] == nome) &
                    (metricas["modelo"] == alvo)
                ]

                valor = filtro["acuracia"].iloc[0]

            valores[alvo].append(valor * 100)

    x = np.arange(len(nomes))
    largura = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    barras_categoria = ax.bar(
        x - largura / 2,
        valores["categoria"],
        largura,
        label="Categoria"
    )

    barras_responsavel = ax.bar(
        x + largura / 2,
        valores["responsavel"],
        largura,
        label="Responsavel"
    )

    ax.bar_label(barras_categoria, fmt="%.2f%%")
    ax.bar_label(barras_responsavel, fmt="%.2f%%")

    ax.set_xticks(x)
    ax.set_xticklabels(nomes)

    ax.set_ylim(0, 115)
    ax.set_ylabel("Acuracia (%)")
    ax.set_title("Comparacao do desempenho dos modelos")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTADOS / "comparacao_acuracias.png",
        dpi=300
    )

    plt.close(fig)

    # Grafico dos resultados da validacao cruzada
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        cv["fold"],
        cv["categoria"] * 100,
        marker="o",
        linewidth=3,
        label="Categoria"
    )

    ax.plot(
        cv["fold"],
        cv["responsavel"] * 100,
        marker="x",
        linestyle="--",
        label="Responsavel"
    )

    ax.set_xticks(cv["fold"])
    ax.set_ylim(0, 105)

    ax.set_xlabel("Fold")
    ax.set_ylabel("Acuracia (%)")
    ax.set_title("Validacao cruzada - 5 folds")

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTADOS / "validacao_cruzada.png",
        dpi=300
    )

    plt.close(fig)


# ETAPA 10: EXECUCAO PRINCIPAL

def main():

    verificar_saidas()

    hashes_antes = verificar_integridade()

    metricas = []

    relatorio = [
        "AUDITORIA DOS MODELOS DE TRIAGEM DE CHAMADOS",
        "Projeto SENAI - Processamento de Linguagem Natural",
        "",
        "Experimento A: dataset original com duplicidades.",
        "Experimento B: dataset tratado sem duplicidades.",
        "Testes ineditos: chamados simulados.",
        "Probabilidades estimadas nao calibradas."
    ]

    df_original = carregar_dataset(DATASET_ORIGINAL)
    df_tratado = carregar_dataset(DATASET_TRATADO)

    assert len(df_original) == 3000
    assert len(df_tratado) == 94
    assert df_tratado["texto"].is_unique

    # Experimento A: avaliacao com duplicidades
    cat_a, resp_a, teste_a = treinar_experimento(
        DATASET_ORIGINAL,
        "EXPERIMENTO A - DATASET ORIGINAL"
    )

    # Experimento B: avaliacao sem duplicidades
    cat_b, resp_b, teste_b = treinar_experimento(
        DATASET_TRATADO,
        "EXPERIMENTO B - DATASET TRATADO"
    )

    # Verifica a sobreposicao de textos entre treino e teste
    for nome, df, teste in [
        ("original", df_original, teste_a),
        ("tratado", df_tratado, teste_b)
    ]:

        treino = df.drop(index=teste.index)

        sobreposicao = teste["texto"].isin(
            set(treino["texto"])
        ).mean()

        mensagem = (
            f"Sobreposicao de textos - {nome}: "
            f"{sobreposicao:.2%}"
        )

        print(mensagem)
        relatorio.append(mensagem)

        if nome == "tratado":
            assert sobreposicao == 0

    relatorio.append(
        "O experimento original apresenta vazamento "
        "de dados por duplicidade."
    )

    avaliar_modelos(
        cat_a,
        resp_a,
        teste_a,
        "original",
        metricas,
        relatorio
    )

    avaliar_modelos(
        cat_b,
        resp_b,
        teste_b,
        "tratado",
        metricas,
        relatorio
    )

    cv = executar_validacao_cruzada(
        df_tratado,
        relatorio
    )

    ineditos = testar_chamados_ineditos(
        cat_b,
        resp_b,
        df_tratado,
        metricas,
        relatorio
    )

    df_metricas = pd.DataFrame(metricas)

    gerar_graficos(df_metricas, cv)

    # Exporta os resultados em formato CSV
    df_metricas.to_csv(
        RESULTADOS / "relatorio_metricas.csv",
        index=False,
        encoding="utf-8-sig",
        mode="x"
    )

    cv.to_csv(
        RESULTADOS / "validacao_cruzada.csv",
        index=False,
        encoding="utf-8-sig",
        mode="x"
    )

    ineditos.to_csv(
        RESULTADOS / "testes_ineditos.csv",
        index=False,
        encoding="utf-8-sig",
        mode="x"
    )

    # Confirma que os arquivos originais foram preservados
    hashes_depois = verificar_integridade()

    assert hashes_antes == hashes_depois

    relatorio.append(
        "\nArquivos protegidos preservados: True"
    )

    relatorio.append(
        "Nenhum modelo foi salvo ou sobrescrito."
    )

    relatorio.append(
        "A base tratada ainda possui textos semelhantes."
    )

    relatorio.append(
        "Os testes simulados nao comprovam desempenho "
        "em ambiente real de producao."
    )

    relatorio.append("\n=== INTEGRIDADE SHA256 ===")

    for nome, sha256 in hashes_depois.items():

        relatorio.append(f"{nome}: {sha256}")

    with (RESULTADOS / "relatorio_auditoria.txt").open(
        "x",
        encoding="utf-8"
    ) as arquivo:

        arquivo.write("\n".join(relatorio))

    # Confirma que todos os resultados foram gerados
    print("\n=== ARQUIVOS GERADOS ===")

    for nome in ARQUIVOS_SAIDA:

        arquivo = RESULTADOS / nome

        assert arquivo.is_file()
        assert arquivo.stat().st_size > 0

        print(
            f"{nome} | "
            f"{arquivo.stat().st_size} bytes"
        )

    print("\n=== RESUMO DAS METRICAS ===")
    print(df_metricas.to_string(index=False))

    print("\n=== VALIDACAO FINAL ===")
    print("Arquivos originais preservados: True")
    print("Modelos existentes preservados: True")
    print(f"Arquivos gerados: {len(ARQUIVOS_SAIDA)}")

    print("\nAUDITORIA CONCLUIDA COM SUCESSO!")


if __name__ == "__main__":
    main()
