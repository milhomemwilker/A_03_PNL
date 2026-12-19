from pathlib import Path

import streamlit as st
import joblib
import spacy

# Configuração da página
st.set_page_config(
    page_title="Triagem de suporte",
    page_icon="🖥️"
)

# Localiza o modelo na mesma pasta deste script.
CAMINHO_MODELO = Path(__file__).resolve().parent / "modelo_chamados.pkl"


# Carregamento de recursos: evita recarregar a cada interação.
@st.cache_resource
def carregar_modelo():
    return joblib.load(CAMINHO_MODELO)


@st.cache_resource
def carregar_nlp():
    return spacy.load("pt_core_news_sm")


try:
    modelo = carregar_modelo()
    nlp = carregar_nlp()
except Exception as erro:
    st.error(f"Erro ao carregar o modelo ou o spaCy: {erro}")
    st.stop()


# Lógica de processamento
def analisar_chamado(texto_usuario):
    # Análise linguística com spaCy
    doc = nlp(texto_usuario)

    # Reconhecimento de entidades
    entidades = [(ent.text, ent.label_) for ent in doc.ents]

    # Mesmo pré-processamento utilizado no treinamento:
    # lematização, minúsculas e remoção de pontuação.
    texto_limpo = " ".join([
        token.lemma_.lower()
        for token in doc
        if not token.is_punct
    ])

    # Predição da categoria e probabilidade estimada pelo modelo
    categoria_predita = modelo.predict([texto_limpo])[0]
    probs = modelo.predict_proba([texto_limpo])[0]
    confianca = max(probs) * 100

    return categoria_predita, confianca, entidades


# Interface gráfica (chat)
st.title("Triagem de suporte")
st.markdown("Descreva o problema em poucas palavras.")

# Inicializa o histórico da conversa.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Exibe as mensagens anteriores.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Recebe a descrição do chamado.
if prompt := st.chat_input("Ex: O servidor AWS parou de responder..."):
    if not prompt.strip():
        st.warning("Informe uma descrição válida para o chamado.")
        st.stop()

    # Exibe e registra a mensagem do usuário.
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Classifica o chamado.
    categoria, confianca, ents = analisar_chamado(prompt)

    # Formata a resposta, incluindo a categoria prevista.
    resposta_md = (
        "**Análise do chamado**\n\n"
        f"- **Categoria:** {categoria}\n"
        f"- **Confiança estimada:** {confianca:.2f}%"
    )

    # Exibe as entidades reconhecidas, quando existirem.
    if ents:
        resposta_md += "\n\n**Entidades detectadas:**"
        for ent in ents:
            resposta_md += f"\n- *{ent[0]}* ({ent[1]})"

    # Sugestões de encaminhamento (não executam ações externas).
    acoes = {
        "Infraestrutura": "Encaminhar para a equipe N2 - SysAdmin.",
        "Acesso": "Verificar logs de autenticação e Active Directory.",
        "Hardware": "Abrir ordem de serviço para suporte de campo.",
        "Software": "Verificar disponibilidade de licenças."
    }

    acao = acoes.get(categoria, "Triagem manual necessária.")
    resposta_md += f"\n\n⚙️ **Ação sugerida:** {acao}"

    # Exibe e registra a resposta do assistente.
    with st.chat_message("assistant"):
        st.markdown(resposta_md)

    st.session_state.messages.append({
        "role": "assistant",
        "content": resposta_md
    })
