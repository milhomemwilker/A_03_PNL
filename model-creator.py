#ETAPA 1: IMPORTACAO DE BIBLIOTECAS
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
import spacy
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

#ETAPA 2: CARREGAMENTO DO DATASET

print("Carregando dataset...")
df = pd.read_csv("dataset_chamados.csv")

#ETAPA 3: CARREGAMENTO DO MODELO DE LINGUAGEM DO SPACY
nlp = spacy.load("pt_core_news_sm")

#ETAPA 4: PRE-PROCESSAMENTO DE TEXTO
def preproc(texto):
    # Tokenização, remoção de stopwords e lematização
    doc = nlp(texto)

    return " ".join([
        token.lemma_.lower() 
        for token in doc
        if not token.is_punct
    ])

print("processando chamados, poe levar alguns minutos...")

df ['texto-preproc'] = df['texto'].apply(preproc)

#ETAPA 5: DIVISAO DOS DADOS EM TREINO E TESTE
x_train, x_test, y_train, y_test = train_test_split(
    df['texto-preproc'], 
    df['categoria'], 
    test_size=0.2

)

#ETAPA 6: CRIACAO PIPELINE DE MACHINE LEARNING E TREINAMENTO DO MODELO
model_pipeline = make_pipeline(
    TfidfVectorizer(), 
    MultinomialNB()
    
)

print("Iniciando o treinamento do modelo...")

model_pipeline.fit(x_train, y_train)

print("Treinamento concluído com sucesso!")

#ETAPA 7: SALVAMENTO DO MODELO TREINADO

joblib.dump(model_pipeline, "modelo_chamados.pkl")
