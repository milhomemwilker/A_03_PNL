# A_03_AULA SENAI_PNL — Classificação de chamados de TI

**Versão:** 0.4.0  
**Data:** 19/12/2026  
**Status:** Em desenvolvimento — modelo treinado e salvo; interface Streamlit funcional e quatro testes manuais realizados. Avaliação formal do desempenho pendente.

Projeto desenvolvido durante a atividade de Inteligência Artificial Generativa do SENAI, com foco em Processamento de Linguagem Natural (PLN, ou NLP em inglês) aplicado ao suporte de Tecnologia da Informação. A identificação PNL foi mantida no nome do projeto.

## 1. Objetivo

Desenvolver uma solução de aprendizado supervisionado capaz de classificar chamados de TI a partir de suas descrições em linguagem natural. A proposta é auxiliar a triagem dos chamados nas categorias Acesso, Infraestrutura, Software e Hardware.

Nesta versão, as etapas 1 a 8 foram implementadas e executadas no ambiente de aula. O classificador Multinomial Naive Bayes foi treinado com textos vetorizados por TF-IDF, salvo em disco e integrado a uma interface Streamlit. Foram realizados quatro testes manuais de classificação: três acertos e um erro. A avaliação formal do desempenho em um conjunto de teste independente continua pendente.

## 2. Tecnologias utilizadas

Ambiente de desenvolvimento: Windows, PowerShell e Visual Studio Code.

| Componente | Versão registrada | Finalidade |
| --- | --- | --- |
| Python | 3.12.0 | Linguagem de programação |
| pip | 26.3.1 | Gerenciamento de pacotes |
| pandas | 3.1.2 | Leitura e manipulação do dataset |
| nltk | 3.10.4 | Recursos de processamento linguístico |
| spaCy | 3.8.21 | Tokenização e lematização dos textos |
| scikit-learn | 1.10.0 | Vetorização, classificação e avaliação |
| Streamlit | 1.68.0 | Interface web de triagem em formato de chat |
| joblib | 1.6.0 | Salvamento e carregamento do modelo treinado |
| pt_core_news_sm | 3.8.0 | Modelo linguístico do spaCy em português |

As versões foram registradas a partir das saídas do terminal do ambiente de aula. O arquivo `requirements.txt` contém também as dependências dos pacotes e a referência ao modelo do spaCy com hash SHA-256.

O NLTK foi instalado e testado separadamente, mas ainda não é utilizado pela função de pré-processamento atual, que utiliza o spaCy.

## 3. Estrutura do projeto

```text
A_03_PNL/
├── .venv/                 # Ambiente virtual local
├── dataset_chamados.csv   # Base original dos chamados
├── model-creator.py       # Código em desenvolvimento
├── modelo_chamados.pkl    # Pipeline treinado e salvo
├── app_ui.py              # Interface de triagem com Streamlit
├── requirements.txt       # Dependências e versões
└── README.md              # Documentação do projeto
```

Para uma futura publicação no GitHub, recomenda-se adicionar um arquivo `.gitignore` com, pelo menos, as entradas `.venv/`, `.venv-*/`, `__pycache__/` e `*.pyc`. Não é necessário versionar o ambiente virtual. A publicação do dataset depende da autorização para compartilhar seus dados.

## 4. Preparação do ambiente

Os comandos a seguir consideram o PowerShell aberto na pasta do projeto. É necessário ter o Python 3.12 instalado.

### 4.1. Criar e ativar o ambiente virtual

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip --version
python -m pip install --upgrade pip
```

Para confirmar o interpretador utilizado:

```powershell
python -c "import sys; print(sys.executable)"
```

O caminho deve terminar em `.venv\Scripts\python.exe`.

### 4.2. Instalar as bibliotecas

Com o ambiente virtual ativo, a instalação inicial foi realizada com:

```powershell
python -m pip install pandas nltk spacy scikit-learn streamlit joblib
python -m pip check
python -c "import pandas, nltk, spacy, sklearn, streamlit, joblib; print('Todas as bibliotecas foram importadas com sucesso!')"
python -m pip show pandas nltk spacy scikit-learn streamlit joblib
```

Na reprodução do projeto, prefira instalar as versões registradas em `requirements.txt`, conforme a seção 4.5. O comando de instalação sem versões pode resultar em versões diferentes.

### 4.3. Configurar o NLTK

```powershell
python -m nltk.downloader punkt punkt_tab stopwords rslp
```

| Recurso | Finalidade |
| --- | --- |
| punkt / punkt_tab | Dados para modelos de tokenização Punkt |
| stopwords | Lista de palavras comuns, incluindo palavras em português |
| rslp | Regras de stemming para português |

Teste realizado:

```powershell
python -c "from nltk.tokenize import word_tokenize; from nltk.corpus import stopwords; from nltk.stem import RSLPStemmer; print('Tokens:', word_tokenize('Estamos estudando inteligencia artificial.', language='portuguese')); print('Stopwords:', len(stopwords.words('portuguese'))); print('Stemming:', RSLPStemmer().stem('estudando')); print('NLTK validado com sucesso!')"
```

Resultados registrados:

```text
Tokens: ['Estamos', 'estudando', 'inteligencia', 'artificial', '.']
Stopwords: 207
Stemming: estud
NLTK validado com sucesso!
```

Durante o download foi apresentado um `RuntimeWarning`, mas a instalação foi concluída e os testes funcionais passaram. No computador de aula, os recursos foram armazenados em `%APPDATA%\nltk_data`, fora da `.venv`.

### 4.4. Configurar o spaCy

```powershell
python -m spacy download pt_core_news_sm
python -m spacy validate
python -c "import spacy; nlp = spacy.load('pt_core_news_sm'); doc = nlp('Estamos estudando inteligência artificial.'); print([(token.text, token.lemma_, token.pos_) for token in doc])"
```

A compatibilidade entre spaCy 3.8.21 e o modelo 3.8.0 foi confirmada pelo comando de validação.

Resultado registrado:

```text
[('Estamos', 'estar', 'AUX'), ('estudando', 'estudar', 'VERB'), ('inteligência', 'inteligência', 'NOUN'), ('artificial', 'artificial', 'ADJ'), ('.', '.', 'PUNCT')]
```

O teste demonstra que o modelo identifica os tokens, os lemas (formas básicas das palavras) e as classes gramaticais.

### 4.5. Registrar e reproduzir as dependências

O arquivo `requirements.txt` foi gerado e conferido utilizando:

```powershell
python -m pip check
python -m pip freeze | Out-File -FilePath requirements.txt -Encoding ascii
Get-Item requirements.txt
Get-Content requirements.txt
```

Para recriar o ambiente em outro computador, após criar e ativar a `.venv`, execute:

```powershell
python -m pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords rslp
python -m pip check
python -m spacy validate
```

O modelo do spaCy já está referenciado no arquivo de dependências; os recursos do NLTK precisam ser baixados separadamente. A reprodução completa em outro computador ainda não foi validada.

## 5. Dataset

O arquivo `dataset_chamados.csv` contém 3.000 registros e duas colunas:

| Coluna | Descrição |
| --- | --- |
| `texto` | Descrição original do chamado (entrada prevista, X) |
| `categoria` | Categoria atribuída ao chamado (variável-alvo, y) |

Exemplos reais da base fornecida:

| texto | categoria |
| --- | --- |
| Erro de licença no Teams | Software |
| Atualizar versão do Teams | Software |
| Notebook superaquecendo | Hardware |
| Preciso de permissão de admin no AD | Acesso |
| Instalar o Excel na minha máquina | Software |

### Distribuição das classes

| Categoria | Registros | Percentual |
| --- | ---: | ---: |
| Acesso | 771 | 25,70% |
| Infraestrutura | 770 | 25,67% |
| Software | 740 | 24,67% |
| Hardware | 719 | 23,97% |
| **Total** | **3.000** | **100%** |

Percentuais arredondados individualmente. As classes estão relativamente equilibradas.

### Qualidade dos dados

- Campos vazios nas duas colunas: 0.
- Textos distintos: 94.
- Linhas duplicadas além da primeira ocorrência: 2.906 (96,87%).

A duplicidade é um ponto de atenção: chamados idênticos podem aparecer no treino e no teste, aumentando artificialmente as métricas. A divisão atual segue a atividade de aula e não separa os textos duplicados por grupo. Para uma avaliação confiável da generalização, será necessário definir o tratamento das duplicidades e manter textos iguais em um único conjunto. Nenhuma linha foi removida e o CSV original foi preservado.

## 6. Desenvolvimento do código

O arquivo `model-creator.py` está organizado nas sete etapas abaixo. O trecho reproduz a lógica atual apresentada em aula, com comentários explicativos e a mensagem de processamento revisada.

```python
# ETAPA 1: IMPORTACAO DE BIBLIOTECAS
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
import spacy
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ETAPA 2: CARREGAMENTO DO DATASET
print("Carregando dataset...")
df = pd.read_csv("dataset_chamados.csv")

# ETAPA 3: CARREGAMENTO DO MODELO DE LINGUAGEM DO SPACY
nlp = spacy.load("pt_core_news_sm")

# ETAPA 4: PRE-PROCESSAMENTO DE TEXTO
def preproc(texto):
    # Tokenização e análise linguística
    doc = nlp(texto)

    # Lematização, conversão para minúsculas e remoção de pontuação
    return " ".join([
        token.lemma_.lower()
        for token in doc
        if not token.is_punct
    ])

print("Processando chamados, pode levar alguns minutos...")

# Aplica a função a cada texto original, criando uma nova coluna
df['texto-preproc'] = df['texto'].apply(preproc)

# ETAPA 5: DIVISAO DOS DADOS EM TREINO E TESTE
x_train, x_test, y_train, y_test = train_test_split(
    df['texto-preproc'],
    df['categoria'],
    test_size=0.2
)

# ETAPA 6: CRIACAO PIPELINE DE MACHINE LEARNING E TREINAMENTO DO MODELO
model_pipeline = make_pipeline(
    TfidfVectorizer(),
    MultinomialNB()
)

print("Iniciando o treinamento do modelo...")
model_pipeline.fit(x_train, y_train)
print("Treinamento concluído com sucesso!")

# ETAPA 7: SALVAMENTO DO MODELO TREINADO
joblib.dump(model_pipeline, "modelo_chamados.pkl")
```

### Etapa 1 — Importações

O pandas e o spaCy são utilizados para leitura e tratamento dos dados. O `train_test_split` divide os dados; `TfidfVectorizer`, `make_pipeline` e `MultinomialNB` integram o treinamento. O joblib salva e recupera o pipeline treinado. O `classification_report` foi importado, mas ainda não foi utilizado para avaliação.

O TF-IDF permite representar os textos numericamente, atribuindo pesos aos termos com base na frequência e na relevância no conjunto de documentos.

### Etapa 2 — Carregamento do dataset

A função `pd.read_csv()` lê o CSV e armazena os dados em um DataFrame chamado `df`.

### Etapa 3 — Carregamento do modelo linguístico

A função `spacy.load()` carrega o pipeline em português. A variável `nlp` permite realizar a análise linguística dos textos.

### Etapa 4 — Pré-processamento

A função `preproc()` recebe um texto e executa:

1. Análise linguística e tokenização com `nlp(texto)`.
2. Extração do lema com `token.lemma_`.
3. Conversão para minúsculas com `.lower()`.
4. Remoção dos tokens de pontuação com `if not token.is_punct`.
5. União dos lemas em uma string com `" ".join()`.

O método `apply(preproc)` aplica essa função à coluna `texto` e cria a coluna `texto-preproc` no DataFrame, sem sobrescrever os textos originais e sem gravar alterações no CSV.

A referência à coluna de origem foi corrigida de `df['texto-preproc']` para `df['texto']`, pois a coluna de destino ainda não existia.

**Importante:** embora o comentário inicial da atividade mencione a remoção de stopwords, essa operação ainda não é realizada pelo código. A condição atual remove apenas pontuação. A decisão de alterar essa lógica será tratada em etapa posterior.

### Etapa 5 — Divisão dos dados em treino e teste

A função `train_test_split()` recebe os textos pré-processados e suas categorias. O parâmetro `test_size=0.2` reserva 20% dos registros para teste.

| Variável | Finalidade | Quantidade decorrente da divisão |
| --- | --- | ---: |
| x_train | Textos de treinamento | 2.400 |
| x_test | Textos de teste | 600 |
| y_train | Categorias de treinamento | 2.400 |
| y_test | Categorias de teste | 600 |

Essas quantidades decorrem do total de 3.000 registros e da proporção 80/20; não foram impressas no terminal da execução registrada. O código de aula ainda não fixa `random_state` nem utiliza `stratify`, portanto a composição dos conjuntos pode variar a cada execução. A divisão aleatória também não impede a presença de textos repetidos nos dois conjuntos.

### Etapa 6 — Pipeline e treinamento

O `make_pipeline()` encadeia duas operações:

1. `TfidfVectorizer()`: aprende o vocabulário e os pesos TF-IDF a partir dos textos de treinamento, convertendo-os em vetores numéricos não negativos.
2. `MultinomialNB()`: classificador probabilístico que aprende as relações entre os termos e as categorias dos chamados.

O método `model_pipeline.fit(x_train, y_train)` ajusta o vetorizador e treina o classificador usando apenas os dados de treinamento. Os dados de teste ficam reservados para avaliação. O pipeline não inclui a função `preproc()`, que é aplicada separadamente; futuras previsões devem usar o mesmo pré-processamento.

A execução de `fit()` foi concluída sem erros relatados. Isso confirma o treinamento, mas não mede a qualidade das previsões. O modelo foi salvo em disco na etapa seguinte.

### Etapa 7 — Salvamento e carregamento do modelo

O método `joblib.dump(model_pipeline, "modelo_chamados.pkl")` grava o pipeline treinado, incluindo o vocabulário e os pesos aprendidos pelo TF-IDF e os parâmetros do classificador MultinomialNB.

A existência do arquivo foi verificada com:

```powershell
Get-Item .\modelo_chamados.pkl | Select-Object Name, Length, LastWriteTime
```

Resultado registrado no PowerShell:

```text
Name                Length LastWriteTime
----                ------ -------------
modelo_chamados.pkl  10042 19/12/2026 13:42:42
```

O carregamento foi validado sem executar novamente o treinamento:

```powershell
.\.venv\Scripts\python.exe -c "import joblib; modelo = joblib.load('modelo_chamados.pkl'); print('Modelo carregado com sucesso!'); print('Pipeline:', modelo); print('Categorias:', modelo.classes_)"
```

Saída registrada:

```text
Modelo carregado com sucesso!
Pipeline: Pipeline(steps=[('tfidfvectorizer', TfidfVectorizer()),
                ('multinomialnb', MultinomialNB())])
Categorias: ['Acesso' 'Hardware' 'Infraestrutura' 'Software']
```

A recuperação do pipeline e das quatro categorias foi confirmada. O arquivo contém 10.042 bytes na execução registrada. O teste não avaliou previsões nem métricas de desempenho.

O pré-processamento com spaCy é externo ao pipeline salvo: a interface Streamlit carrega o mesmo modelo linguístico e aplica a mesma lógica de pré-processamento antes das previsões. Preserve as versões das bibliotecas e carregue apenas arquivos joblib/pickle de origem confiável, pois a desserialização pode executar código. Não é necessário abrir ou editar o arquivo binário manualmente.

**Atenção:** executar novamente o script treina um novo modelo e pode sobrescrever o arquivo salvo. A divisão atual não fixa `random_state`, portanto o conjunto de treinamento pode mudar a cada execução. O conjunto de teste da avaliação deve corresponder ao treinamento efetivamente realizado; ainda não foi persistido pelo script.

### Etapa 8 — Interface gráfica com Streamlit

O arquivo `app_ui.py`, disponibilizado pela professora e adaptado ao projeto, implementa um chat de triagem de chamados. A interface reutiliza o pipeline salvo, sem executar um novo treinamento.

#### Adaptações realizadas

- Correção do nome do arquivo de modelo: de `modelo_triagem.pkl` para `modelo_chamados.pkl`.
- Localização do modelo na pasta do script com `pathlib.Path`.
- Tratamento de exceções com mensagem que informa o erro de carregamento.
- Exibição da categoria prevista e correção da formatação da resposta.
- Remoção da importação não utilizada do pandas.
- Configuração do ícone da página e validação de mensagens vazias.
- Alteração das mensagens para ações sugeridas, sem afirmar que ordens de serviço foram abertas ou outras operações externas executadas.

A lógica de classificação e a estrutura do código da professora foram preservadas.

#### Funcionamento da interface

| Componente | Finalidade |
| --- | --- |
| `st.cache_resource` | Reutiliza o modelo treinado e o spaCy durante as interações da aplicação |
| `joblib.load()` | Carrega o pipeline previamente treinado |
| `spacy.load("pt_core_news_sm")` | Carrega o modelo linguístico em português |
| `analisar_chamado()` | Processa a descrição, identifica entidades e realiza a classificação |
| `modelo.predict()` | Retorna a categoria prevista |
| `modelo.predict_proba()` | Retorna as probabilidades estimadas das categorias |
| `st.chat_input()` e `st.chat_message()` | Recebem e exibem mensagens |
| `st.session_state` | Mantém o histórico do chat na sessão atual |
| Dicionário `acoes` | Define a recomendação de encaminhamento por categoria |

O fluxo atual da aplicação é:

```text
Descrição do chamado
        |
        v
spaCy: análise linguística, entidades, lematização e remoção de pontuação
        |
        v
Pipeline salvo: TF-IDF -> MultinomialNB
        |
        v
Categoria prevista + confiança estimada + entidades
        |
        v
Sugestão de encaminhamento exibida no chat
```

A confiança exibida é a maior probabilidade estimada pelo classificador, multiplicada por 100; não foi calibrada nem representa uma garantia de acerto. O reconhecimento de entidades é uma funcionalidade separada do classificador e pode não encontrar entidades em todo chamado.

| Categoria prevista | Ação sugerida |
| --- | --- |
| Infraestrutura | Encaminhar para a equipe N2 - SysAdmin |
| Acesso | Verificar logs de autenticação e Active Directory |
| Hardware | Abrir ordem de serviço para suporte de campo |
| Software | Verificar disponibilidade de licenças |

As ações são apenas sugestões apresentadas ao usuário. Não existe integração implementada que execute essas operações em sistemas externos. O histórico da sessão também não constitui armazenamento permanente de chamados.

## 7. Como executar

### 7.1. Treinar e salvar o modelo, quando necessário

Com os arquivos CSV e Python na mesma pasta, execute a partir da raiz do projeto somente quando for necessário gerar ou atualizar o modelo:

```powershell
.\.venv\Scripts\python.exe model-creator.py
```

O uso do caminho direto garante que o interpretador do ambiente virtual seja utilizado, mesmo quando a ativação do ambiente não estiver visível no terminal.

A execução do script até o treinamento foi confirmada pelo seguinte registro do terminal:

```text
Carregando dataset...
processando chamados, poe levar alguns minutos...
Iniciando o treinamento do modelo...
Treinamento concluído com sucesso!
```

O texto acima reproduz a saída real do terminal, inclusive a grafia original da mensagem de processamento. O trecho comentado da seção 6 utiliza a mensagem revisada.

A mensagem final indica que o programa concluiu a etapa de treinamento; o salvamento foi confirmado separadamente pela existência do arquivo e pelo carregamento descritos na etapa 7. A conferência individual das dimensões, amostras processadas e distribuição das classes em treino e teste ainda pode ser realizada:

```python
print(df[['texto', 'texto-preproc']].head())
print("Dimensões:", df.shape)
print("Treinamento:", len(x_train), len(y_train))
print("Teste:", len(x_test), len(y_test))
```

Os valores esperados são `(3000, 3)`, 2.400 registros de treinamento e 600 de teste. Esses valores não foram exibidos na execução registrada.

### 7.2. Iniciar a interface Streamlit

Com o arquivo `modelo_chamados.pkl` já gerado, não é necessário executar novamente o script de treinamento. Na pasta principal, utilize:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app_ui.py
```

A inicialização foi confirmada em 19/12/2026 às 14:16:35. O servidor Uvicorn iniciou na porta 8501 e apresentou o endereço local:

```text
Local URL: http://localhost:8501
```

Abra [http://localhost:8501](http://localhost:8501) no navegador. Mantenha o terminal em execução enquanto utiliza a aplicação. Para interromper o servidor, pressione Ctrl+C no terminal. A porta 8501 é utilizada no ambiente de aula; não há publicação externa nem configuração de autenticação nesta versão.

## 8. Testes funcionais da interface

Os quatro testes foram realizados manualmente, inserindo descrições de chamados no chat e comparando a categoria esperada com a previsão efetivamente exibida. Os dados abaixo foram registrados pelo usuário durante a execução da aplicação.

| Teste | Descrição do chamado | Categoria esperada | Categoria prevista | Confiança estimada | Resultado |
| --- | --- | --- | --- | ---: | --- |
| 1 | Meu usuário do Active Directory está bloqueado. | Acesso | Hardware | 87,98% | Incorreto |
| 2 | Meu notebook está superaquecendo e desligando sozinho. | Hardware | Hardware | 88,73% | Correto |
| 3 | O servidor DNS não está resolvendo os nomes da rede. | Infraestrutura | Infraestrutura | 67,03% | Correto |
| 4 | O Microsoft Excel apresenta erro ao iniciar. | Software | Software | 96,04% | Correto |

### Entidades e encaminhamentos exibidos

| Teste | Entidades detectadas | Ação sugerida |
| --- | --- | --- |
| 1 | Active Directory (MISC) | Abrir ordem de serviço para suporte de campo |
| 2 | Nenhuma entidade exibida | Abrir ordem de serviço para suporte de campo |
| 3 | DNS (MISC) | Encaminhar para a equipe N2 - SysAdmin |
| 4 | Microsoft Excel (MISC) | Verificar disponibilidade de licenças |

O chat, o pré-processamento, as previsões, a exibição das probabilidades e o histórico funcionaram nos testes. Não foram executadas ações externas de atendimento.

### Resultados e análise

- Total de testes manuais: **4**.
- Classificações corretas: **3 (75%)**.
- Classificações incorretas: **1 (25%)**.

O chamado de bloqueio de usuário do Active Directory deveria ser classificado como Acesso, mas foi classificado como Hardware com confiança estimada de 87,98%. Isso levou a uma sugestão de encaminhamento incompatível com a natureza do problema.

O resultado evidencia que uma alta probabilidade estimada não garante uma previsão correta. A reduzida diversidade textual da base (94 textos distintos em 3.000 registros), as duplicidades (96,87% das linhas), a representação por termos do TF-IDF e a possível associação inadequada entre palavras e categorias são hipóteses a investigar, não causas já demonstradas.

**Limitação:** os 75% representam apenas a proporção de acertos nos quatro exemplos manuais. A amostra é pequena, não foi selecionada aleatoriamente e não foi comprovado que os textos sejam independentes dos usados no treinamento. Portanto, esse percentual não deve ser divulgado como acurácia geral do modelo ou evidência suficiente de generalização.

A avaliação formal deve usar dados de teste adequados ao modelo treinado e examinar acurácia, precisão, recall e F1-score por classe, matriz de confusão e separação dos textos duplicados. Antes de alterar o treinamento, recomenda-se registrar esse diagnóstico e preservar o modelo atual para comparação.

## 9. Status e validações

| Atividade | Situação |
| --- | --- |
| Criação e identificação da .venv | Validada |
| Atualização do pip | Validada |
| Instalação e importação das seis bibliotecas | Validadas |
| Integridade das dependências | Validada: `No broken requirements found.` |
| Recursos NLTK e testes funcionais | Validados |
| Instalação, compatibilidade e teste do spaCy | Validados |
| Geração do requirements.txt | Validada (1.589 bytes na geração) |
| Etapas 1 a 3 do script | Executadas sem erros relatados |
| Análise da estrutura e duplicidade do CSV | Realizada |
| Função de pré-processamento e aplicação ao dataset | Executadas sem erros relatados; conteúdo dos textos ainda não conferido |
| Remoção de stopwords | Não implementada |
| Divisão dos dados, TF-IDF e treinamento | Executados sem erros relatados |
| Salvamento e carregamento do modelo | Validados: arquivo de 10.042 bytes e quatro categorias recuperadas |
| Interface Streamlit e inicialização | Validadas no ambiente de aula |
| Testes manuais de classificação | Realizados: 3 acertos em 4 exemplos; erro em Acesso |
| Avaliação formal no conjunto de teste | Pendente |
| Reprodução do ambiente em outro computador | Pendente |

## 10. Próximas etapas

- [x] Executar as etapas 4 a 6 e confirmar a conclusão do treinamento.
- [ ] Conferir os textos processados e definir o tratamento das duplicidades.
- [ ] Acompanhar as próximas etapas da atividade de sala de aula.
- [x] Implementar a divisão dos dados, vetorização e classificação.
- [ ] Avaliar o desempenho com dados de teste adequados.
- [x] Salvar e carregar o pipeline treinado com joblib.
- [x] Desenvolver e iniciar a interface Streamlit.
- [x] Realizar quatro testes manuais e registrar a falha de classificação.
- [ ] Investigar a classificação incorreta de Acesso e verificar o risco de vazamento por duplicidades.
- [ ] Calcular métricas formais e matriz de confusão antes de otimizar o modelo.
- [ ] Atualizar esta documentação com os resultados efetivamente obtidos.

O pipeline treinado foi salvo e carregado com sucesso, e a interface funciona nos quatro testes relatados. A qualidade preditiva deve ser investigada: não há métricas formais de desempenho registradas nesta versão.

## 11. Histórico de versões

| Versão | Data | Alterações |
| --- | --- | --- |
| 0.1.0 | 19/12/2026 | Documentação inicial do ambiente, dependências, dataset, testes e etapas 1 a 4 do código. |
| 0.2.0 | 19/12/2026 | Inclusão das etapas 5 e 6, pipeline TF-IDF + MultinomialNB e confirmação da execução do treinamento; avaliação pendente. |
| 0.3.0 | 19/12/2026 | Inclusão da etapa 7, salvamento do pipeline, tamanho do arquivo e validação do carregamento e das quatro categorias; avaliação pendente. |
| 0.4.0 | 19/12/2026 | Inclusão da interface Streamlit, adaptações do app_ui.py, inicialização confirmada e registro dos quatro testes manuais, incluindo a falha em Acesso; avaliação formal pendente. |

---

Projeto acadêmico — atividade do curso de Inteligência Artificial Generativa do SENAI.
