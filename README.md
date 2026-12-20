# Classificação Inteligente de Chamados de TI

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Machine Learning](https://img.shields.io/badge/ML-Random%20Forest-green)
![PLN](https://img.shields.io/badge/PLN-TF--IDF-orange)
![Streamlit](https://img.shields.io/badge/Interface-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Em%20desenvolvimento-yellow)

**Projeto acadêmico — SENAI Almirante Tamandaré**

Curso de Inteligência Artificial Generativa.

- Versão do projeto: 0.6.0
- Versão dos modelos: V1
- Versão da interface: V1.1
- Data: 20/12/2026
- Status: em desenvolvimento

## 1. Objetivo

Desenvolver uma solução de Machine Learning e Processamento
de Linguagem Natural (PLN) capaz de analisar descrições de
chamados de suporte técnico, identificar suas categorias
e recomendar os profissionais responsáveis.

A aplicação auxilia a triagem de chamados de TI, mantendo
a necessidade de supervisão humana.

## 2. Tecnologias utilizadas

| Tecnologia | Versão | Finalidade |
|---|---|---|
| Python | 3.12.0 / 3.12.13 | Windows / Ubuntu |
| Pyenv | 2.7.1 | Gerenciamento do Python no Ubuntu |
| pandas | 3.1.2 | Manipulação dos dados |
| scikit-learn | 1.10.0 | Machine Learning |
| spaCy | 3.8.21 | Processamento linguístico e NER |
| pt_core_news_sm | 3.8.0 | Modelo linguístico em português |
| Streamlit | 1.68.0 | Interface web |
| joblib | 1.6.0 | Armazenamento dos modelos |
| Matplotlib | 3.11.2 | Visualização de resultados |
| seaborn | 0.13.2 | Matrizes de confusão |

## 3. Conhecendo o dataset

A base fornecida contém 3.000 chamados técnicos,
distribuídos em quatro categorias e cinco responsáveis.

| Categoria | Registros originais | Registros tratados |
|---|---:|---:|
| Acesso | 771 | 21 |
| Hardware | 719 | 11 |
| Infraestrutura | 770 | 37 |
| Software | 740 | 25 |
| Total | 3000 | 94 |

### Qualidade dos dados

- Registros originais: 3.000.
- Registros duplicados removidos: 2.906.
- Registros únicos após tratamento: 94.
- Percentual de duplicidades: 96,87%.
- Campos vazios: 0.
- Datasets originais preservados.

A duplicidade poderia aumentar artificialmente as métricas,
pois textos idênticos apareciam no treinamento e no teste.

## 4. Arquitetura da solução

```mermaid
flowchart TD
    A[Descrição do chamado] --> B[Normalização textual]
    B --> C[TF-IDF]
    C --> D{Vocabulário reconhecido?}
    D -->|Não| E[Suspender classificação]
    D -->|Sim| F[Random Forest - Categoria]
    D -->|Sim| G[Random Forest - Responsável]
    F --> H[Verificação de coerência]
    G --> H
    H --> I[Interface Streamlit]
    A --> J[spaCy - NER]
    J --> I
```

O reconhecimento de entidades com spaCy é complementar
e independente dos classificadores Random Forest.

## 5. Preparação e treinamento

O desenvolvimento foi dividido nas seguintes etapas:

1. Análise e tratamento do dataset.
2. Normalização dos textos.
3. Vetorização utilizando TF-IDF.
4. Divisão estratificada dos dados em treino e teste.
5. Treinamento de dois classificadores independentes.
6. Avaliação, auditoria e integração com Streamlit.

### Configuração dos modelos

| Parâmetro | Configuração |
|---|---|
| Algoritmo | Random Forest |
| Vetorização | TF-IDF |
| Número de modelos | 2 |
| Árvores por modelo | 300 |
| random_state | 42 |
| Treinamento | 80% |
| Teste | 20% |
| Registros de treinamento | 75 |
| Registros de teste | 19 |
| Características aprendidas | 101 |
| Validação cruzada | StratifiedKFold - 5 folds |

O TF-IDF é ajustado somente com os dados de treinamento,
evitando vazamento de informações do conjunto de teste.

## 6. Avaliação dos modelos

| Experimento | Categoria | Responsável |
|---|---:|---:|
| Dataset original | 100% | 100% |
| Dataset tratado | 100% | 100% |
| Validação cruzada | 94,68% | 94,68% |
| Chamados inéditos | 65% | 70% |

### Análise de vazamento de dados

| Indicador | Original | Tratado |
|---|---:|---:|
| Registros de treinamento | 2400 | 75 |
| Registros de teste | 600 | 19 |
| Textos distintos em comum | 90 | 0 |
| Sobreposição de textos no teste | 100% | 0% |

O experimento com o dataset original possui vazamento
de dados e não deve ser utilizado como evidência de
capacidade de generalização.

A remoção das duplicidades eliminou a sobreposição
de textos idênticos, mas não a semelhança entre os
modelos de frases existentes na base.

### Comparação das acurácias

![Comparação das acurácias](resultados/comparacao_acuracias.png)

### Validação cruzada

- Número de folds: 5.
- Acurácia média: 94,68% para ambos os modelos.
- Desvio padrão: 4,71 pontos percentuais.
- Sobreposição de textos idênticos: 0%.

![Validação cruzada](resultados/validacao_cruzada.png)

### Testes com chamados inéditos

Foram elaboradas 20 novas descrições para investigar
o comportamento dos modelos diante de variações textuais.

| Indicador | Resultado |
|---|---:|
| Categoria correta | 13/20 - 65% |
| Responsável correto | 14/20 - 70% |
| Ambas as previsões corretas | 12/20 - 60% |
| Previsões incoerentes | 3/20 - 15% |

Esses exemplos foram elaborados para diagnóstico e não
constituem uma amostra representativa de produção.

### Matriz de confusão - Categoria

![Matriz de categoria](resultados/matriz_categoria_ineditos.png)

### Matriz de confusão - Responsável

![Matriz de responsável](resultados/matriz_responsavel_ineditos.png)

Os resultados demonstram a necessidade de ampliar
a diversidade textual e o vocabulário técnico.

## 7. Interface Streamlit

A aplicação apresenta:

- Chat para descrição de chamados.
- Categoria prevista.
- Profissional recomendado.
- Probabilidades estimadas pelos classificadores.
- Verificação de coerência das previsões.
- Reconhecimento de entidades com spaCy.
- Orientações técnicas.
- Histórico temporário da sessão.
- Indicadores da auditoria.

As probabilidades apresentadas não foram calibradas
e não representam garantia de acerto.

A aplicação não realiza encaminhamentos automáticos
nem executa ações em sistemas externos.

### Atualização da interface V1.1

Foram aplicadas duas correções:

- BUG-006: bloquear classificações quando nenhuma
  palavra for reconhecida pelo TF-IDF.
- MEL-006: suspender orientações técnicas quando
  categoria e responsável forem incompatíveis.

As alterações passaram pela validação de sintaxe e pelos seis testes de regressão realizados no Ubuntu.

| Teste | Cenário | Resultado |
|---|---|---|
| R01 | Vocabulário desconhecido | Aprovado |
| R02 | Previsões incoerentes | Aprovado |
| R03 | Previsões coerentes | Aprovado |
| R04 | Reconhecimento de entidades | Aprovado |
| R05 | Entrada contendo apenas espaços | Aprovado |
| R06 | Limpeza do histórico | Aprovado |

Resultado: 6/6 testes funcionais aprovados. Esse resultado não representa a acurácia dos modelos.

O contador inclui entradas não vazias cuja classificação foi suspensa. A diferenciação entre chamados recebidos e classificados permanece como melhoria futura.

## 8. Estrutura do projeto

```text
A_03_PNL/
├── app.py
├── app_ui.py
├── model-creator.py
├── treinar_modelos.py
├── auditoria_modelos.py
├── dataset_chamados.csv
├── dataset_chamados_com_responsavel.csv
├── dataset_chamados_tratado.csv
├── modelo_chamados.pkl
├── modelo_categoria.pkl
├── modelo_responsavel.pkl
├── resultados/
├── conclusao.txt
├── requirements.txt
├── .gitignore
├── RELATORIO_MIGRACAO.md
└── README.md
```

O modelo Naive Bayes e sua interface original foram
preservados como registro da primeira atividade.

## 9. Como executar

### Clonar o repositório

```powershell
git clone https://github.com/milhomemwilker/A_03_PNL.git
cd A_03_PNL
```

### Criar o ambiente virtual no Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

### Executar a aplicação

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Acesse: http://127.0.0.1:8502

Os modelos já estão treinados. Não é necessário
executar novamente o treinamento para usar a interface.

Carregue somente arquivos pickle/joblib de origem confiável.

### Executar no Ubuntu

Ambiente validado em 20/12/2026: Ubuntu 26.04.1 LTS, Python nativo 3.14.4, Python do projeto 3.12.13, Pyenv 2.7.1 e Pip 26.3.1.

Com o Pyenv e as dependências de compilação previamente instalados, execute na pasta do projeto, em uma instalação sem ambiente virtual existente:

```bash
pyenv install -s 3.12.13
PYENV_VERSION=3.12.13 pyenv exec python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip==26.3.1
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
```

Para executar a aplicação com o ambiente virtual ativo:

```bash
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Acesse: http://127.0.0.1:8502. Para encerrar, pressione Ctrl+C e execute `deactivate`.

### Validação da migração Windows para Ubuntu

| Indicador | Resultado |
|---|---|
| Etapas da migração | 9/9 concluídas |
| Testes de regressão | 6/6 aprovados |
| Integridade SHA-256 dos modelos | 3/3 aprovados |
| Conflitos de dependências | Nenhum detectado |
| Resultados da auditoria preservados | 12/12 arquivos |
| Novos treinamentos | Nenhum |
| Alterações nos códigos durante a migração | Nenhuma |
| Integridade do repositório Git | Validada |

O Python nativo foi preservado. Os modelos treinados no Windows foram carregados e utilizados no Ubuntu sem retreinamento.

### Treinamento e auditoria

O script treinar_modelos.py executa os experimentos
com os datasets original e tratado, sem salvar novos modelos.

O script auditoria_modelos.py gera métricas, gráficos
e relatórios. Por segurança, ele interrompe a execução
quando os arquivos de saída já existem.

Os resultados publicados correspondem à auditoria realizada no ambiente de desenvolvimento.

A reprodução integral da auditoria em uma instalação nova permanece pendente. O script inclui uma verificação de um arquivo preliminar não publicado. Também será necessário revisar a portabilidade dos hashes entre Windows e Linux e o tratamento de saídas existentes. Os resultados originais foram preservados.

## 10. Status e próximas etapas

- [x] Análise do dataset.
- [x] Tratamento das duplicidades.
- [x] Processamento de Linguagem Natural.
- [x] Treinamento dos dois modelos Random Forest.
- [x] Avaliação e matrizes de confusão.
- [x] Validação cruzada.
- [x] Testes com chamados inéditos.
- [x] Armazenamento e validação dos modelos.
- [x] Desenvolvimento da interface Streamlit.
- [x] Dez testes funcionais iniciais.
- [x] Aplicação das correções BUG-006 e MEL-006.
- [x] Testes de regressão da interface V1.1.
- [ ] Relatório consolidado de bugs e melhorias.
- [x] Validação final no Ubuntu.
- [x] Validação da visibilidade pública do repositório.
- [ ] Revisão dos comentários didáticos dos códigos Python.
- [ ] Reprodução integral da auditoria em uma nova instalação.
- [ ] Diferenciação entre chamados recebidos e classificados.
- [ ] Ampliação da diversidade do dataset.

Dos dez testes funcionais iniciais, nove foram aprovados
e um foi parcialmente aprovado. Esse resultado não
representa a acurácia dos modelos.

## 11. Conclusão

Os modelos atenderam ao objetivo didático da atividade,
demonstrando a aplicação de PLN e Machine Learning
na classificação de chamados técnicos.

Entretanto, os resultados com novas descrições evidenciam
limitações na capacidade de generalização.

Recomenda-se manter os modelos V1 como referência
acadêmica, ampliar a diversidade dos dados e realizar
novos treinamentos e avaliações antes de uma implantação
em ambiente corporativo.

A migração para Ubuntu demonstrou a portabilidade da aplicação e dos modelos treinados. A aprovação dos testes funcionais não elimina as limitações de generalização dos modelos V1.

Consulte também o arquivo [conclusao.txt](conclusao.txt).

Para detalhes da migração, consulte o [Relatório de Migração](RELATORIO_MIGRACAO.md).

## 12. Histórico de versões

| Versão | Descrição |
|---|---|
| 0.1.0 | Preparação do ambiente e análise inicial |
| 0.2.0 | Treinamento do modelo Naive Bayes |
| 0.3.0 | Armazenamento e validação do modelo |
| 0.4.0 | Interface original e testes manuais |
| 0.5.0 | Random Forest, auditoria, recomendação de responsável e interface V1.1 |
| 0.6.0 | Migração para Ubuntu, testes de regressão e documentação multiplataforma |

---

Projeto acadêmico desenvolvido durante o curso de
Inteligência Artificial Generativa do SENAI.

Autor: Wilker Milhomem
