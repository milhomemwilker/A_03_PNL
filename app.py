# =========================================================
# PROJETO SENAI - PROCESSAMENTO DE LINGUAGEM NATURAL
# Triagem inteligente de chamados tecnicos
# Versao 1.1
# =========================================================


# ETAPA 1: IMPORTACAO DAS BIBLIOTECAS

from pathlib import Path

import joblib
import pandas as pd
import spacy
import streamlit as st

from treinar_modelos import normalizar_texto


# ETAPA 2: CONFIGURACOES DA INTERFACE

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Triagem Inteligente de Chamados",
    page_icon="🛠️",
    layout="wide"
)


# ETAPA 3: REGRAS DE NEGOCIO

# Relaciona as categorias aos profissionais
# identificados durante a analise do dataset.

RESPONSAVEIS = {
    "Acesso": ["Ana Souza"],
    "Hardware": ["Bruno Lima"],
    "Infraestrutura": ["Carla Mendes"],
    "Software": ["Diego Santos", "Eduardo Costa"]
}


# Orientacoes tecnicas apresentadas ao usuario.
# Estas orientacoes nao sao geradas pelo Random Forest.

ORIENTACOES = {
    "Acesso": (
        "Verificar credenciais, permissoes, "
        "bloqueios de conta e autenticacao."
    ),

    "Hardware": (
        "Verificar conexoes fisicas, perifericos, "
        "alimentacao e funcionamento do equipamento."
    ),

    "Infraestrutura": (
        "Verificar conectividade, servidores, "
        "servicos ativos e logs de eventos."
    ),

    "Software": (
        "Verificar instalacao, atualizacoes, "
        "licenciamento e logs da aplicacao."
    )
}


# ETAPA 4: CARREGAMENTO DOS MODELOS

# O cache evita carregar os modelos novamente
# a cada interacao do usuario com a interface.

@st.cache_resource
def carregar_modelos():

    modelo_categoria = joblib.load(
        BASE_DIR / "modelo_categoria.pkl"
    )

    modelo_responsavel = joblib.load(
        BASE_DIR / "modelo_responsavel.pkl"
    )

    return modelo_categoria, modelo_responsavel


# Carrega o modelo de linguagem portuguesa do spaCy.
# Ele sera utilizado apenas para reconhecer entidades.

@st.cache_resource
def carregar_spacy():

    return spacy.load("pt_core_news_sm")


# ETAPA 5: ANALISE DO CHAMADO

def analisar_chamado(
    texto,
    modelo_categoria,
    modelo_responsavel,
    nlp=None
):

    # Aplica o mesmo tratamento utilizado no treinamento.

    texto_normalizado = normalizar_texto(texto)

    if not texto_normalizado:
        raise ValueError("Descricao vazia.")


    # BUG-006: verifica o vocabulario antes das previsoes.
    # Um vetor vazio nao oferece evidencia textual ao modelo.

    vetor_categoria = modelo_categoria.named_steps[
        "tfidf"
    ].transform([texto_normalizado])

    vetor_responsavel = modelo_responsavel.named_steps[
        "tfidf"
    ].transform([texto_normalizado])

    vocabulario_reconhecido = (
        vetor_categoria.nnz > 0
        and vetor_responsavel.nnz > 0
    )

    if not vocabulario_reconhecido:

        return {
            "texto": texto,
            "categoria": None,
            "responsavel": None,
            "prob_categoria": None,
            "prob_responsavel": None,
            "coerente": None,
            "vocabulario_reconhecido": False,
            "entidades": [],
            "orientacao": None
        }

    # Realiza as duas previsoes de forma independente.

    categoria = modelo_categoria.predict(
        [texto_normalizado]
    )[0]

    responsavel = modelo_responsavel.predict(
        [texto_normalizado]
    )[0]


    # Recupera as probabilidades estimadas.

    prob_categoria = float(
        modelo_categoria.predict_proba(
            [texto_normalizado]
        )[0].max()
    )

    prob_responsavel = float(
        modelo_responsavel.predict_proba(
            [texto_normalizado]
        )[0].max()
    )


    # Verifica se o profissional previsto pertence
    # a categoria identificada pelo primeiro modelo.

    coerente = responsavel in RESPONSAVEIS.get(
        categoria, []
    )


    # Identifica entidades com o spaCy.
    # As entidades nao interferem nas previsoes.

    entidades = []

    if nlp is not None:

        doc = nlp(texto)

        entidades = [
            {
                "texto": entidade.text,
                "tipo": entidade.label_
            }
            for entidade in doc.ents
        ]


    # Organiza os resultados em um dicionario.

    return {
        "texto": texto,
        "categoria": categoria,
        "responsavel": responsavel,
        "prob_categoria": prob_categoria,
        "prob_responsavel": prob_responsavel,
        "coerente": coerente,
        "vocabulario_reconhecido":
            vocabulario_reconhecido,
        "entidades": entidades,
        "orientacao": (
            ORIENTACOES.get(
                categoria,
                "Solicitar avaliacao tecnica."
            )
            if coerente else None
        )
    }


# ETAPA 6: APRESENTACAO DOS RESULTADOS

def exibir_resultado(resultado):

    # BUG-006: nao apresenta previsoes sem vocabulario valido.

    if not resultado["vocabulario_reconhecido"]:

        st.error(
            "Nenhuma palavra reconhecida pelo modelo. "
            "Classificacao suspensa."
        )

        st.info(
            "Descreva novamente o problema tecnico, "
            "incluindo equipamentos, sistemas ou sintomas."
        )

        return

    coluna1, coluna2 = st.columns(2)

    with coluna1:

        st.metric(
            "Categoria prevista",
            resultado["categoria"]
        )

        st.write(
            "Probabilidade estimada: "
            f"{resultado['prob_categoria']:.2%}"
        )

        st.progress(
            resultado["prob_categoria"]
        )


    with coluna2:

        st.metric(
            "Responsavel previsto",
            resultado["responsavel"]
        )

        st.write(
            "Probabilidade estimada: "
            f"{resultado['prob_responsavel']:.2%}"
        )

        st.progress(
            resultado["prob_responsavel"]
        )


    # Apresenta o resultado da verificacao de coerencia.

    if resultado["coerente"]:

        st.success(
            "Categoria e responsavel compativeis."
        )

    else:

        st.warning(
            "Previsoes incoerentes. "
            "Necessaria revisao humana."
        )


    # Apresenta uma orientacao tecnica predefinida.

    # MEL-006: orientacao somente para previsoes coerentes.

    if resultado["coerente"]:

        st.markdown("**Orientacao tecnica sugerida**")

        st.info(resultado["orientacao"])

    else:

        st.info(
            "Orientacao tecnica suspensa "
            "ate revisao humana."
        )


    # Exibe as entidades encontradas pelo spaCy.

    with st.expander("Entidades identificadas - spaCy"):

        if resultado["entidades"]:

            st.dataframe(
                pd.DataFrame(resultado["entidades"]),
                hide_index=True
            )

        else:

            st.caption(
                "Nenhuma entidade identificada."
            )


# ETAPA 7: INTERFACE PRINCIPAL

def main():

    st.title("Triagem Inteligente de Chamados")

    st.caption(
        "Projeto SENAI | Processamento de Linguagem "
        "Natural e Machine Learning | Interface V1.1"
    )

    st.info(
        "Descreva um problema tecnico para receber "
        "uma sugestao de categoria e responsavel."
    )


    # Trata possiveis falhas no carregamento dos modelos.

    try:

        modelo_categoria, modelo_responsavel = (
            carregar_modelos()
        )

    except Exception as erro:

        st.error(
            f"Erro ao carregar os modelos: {erro}"
        )

        st.stop()


    # O spaCy e complementar.
    # Caso falhe, a classificacao continua funcionando.

    try:

        nlp = carregar_spacy()

    except Exception:

        nlp = None

        st.warning(
            "Reconhecimento de entidades indisponivel."
        )


    # Inicializa o historico da sessao.

    if "historico" not in st.session_state:

        st.session_state.historico = []


    # ETAPA 8: BARRA LATERAL

    with st.sidebar:

        st.header("Sobre o projeto")

        st.write("Algoritmo: Random Forest")
        st.write("Vetorizacao: TF-IDF")
        st.write("Categorias: 4")
        st.write("Responsaveis: 5")
        st.write("Versao dos modelos: V1")
        st.write("Versao da interface: V1.1")

        st.divider()

        st.subheader("Resultados da auditoria")

        st.write("Validacao cruzada: 94,68%")
        st.write("Categoria em ineditos: 65%")
        st.write("Responsavel em ineditos: 70%")
        st.write("Acerto conjunto em ineditos: 60%")

        st.divider()

        st.metric(
            "Chamados analisados",
            len(st.session_state.historico)
        )

        if st.button("Limpar historico"):

            st.session_state.historico = []

            st.rerun()

        st.warning(
            "Modelo experimental. "
            "Utilizar com supervisao humana."
        )


    # ETAPA 9: HISTORICO DA CONVERSA

    for resultado in st.session_state.historico:

        with st.chat_message("user"):

            st.text(resultado["texto"])

        with st.chat_message("assistant"):

            exibir_resultado(resultado)


    # ETAPA 10: ENTRADA DE NOVOS CHAMADOS

    texto = st.chat_input(
        "Descreva o problema tecnico..."
    )

    if texto is not None:

        if not texto.strip():

            st.warning(
                "Informe uma descricao valida."
            )

            return

        try:

            resultado = analisar_chamado(
                texto,
                modelo_categoria,
                modelo_responsavel,
                nlp
            )

            st.session_state.historico.append(
                resultado
            )

            st.rerun()

        except Exception as erro:

            st.error(
                f"Erro ao analisar chamado: {erro}"
            )


# ETAPA 11: EXECUCAO DA INTERFACE

if __name__ == "__main__":

    main()
