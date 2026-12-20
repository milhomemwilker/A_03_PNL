# Relatório técnico de migração — Windows para Ubuntu

**Projeto:** A_03_PNL — Triagem inteligente de chamados de TI

**Autor:** Wilker Milhomem

**Curso:** Inteligência Artificial Generativa — SENAI

**Data:** 20/12/2026

**Versão do projeto:** 0.6.0 | **Modelos:** V1 | **Interface:** V1.1

**Repositório:** https://github.com/milhomemwilker/A_03_PNL

## 1. Objetivo

Migrar a aplicação de triagem de chamados de TI do Windows para o Ubuntu, preservando os códigos, datasets, modelos treinados e resultados da auditoria. Verificar a compatibilidade das dependências, o carregamento dos modelos e o funcionamento da interface Streamlit sem retreinamento.

A migração tem caráter acadêmico e não constitui homologação para produção.

## 2. Ambientes de origem e destino

| Componente | Origem | Destino |
|---|---|---|
| Sistema operacional | Windows | Ubuntu 26.04.1 LTS |
| Python do projeto | 3.12.0 | 3.12.13 |
| Python nativo do Ubuntu | Não se aplica | 3.14.4 (preservado) |
| Gerenciador de Python | — | Pyenv 2.7.1 |
| pip do ambiente virtual | 26.3.1 | 26.3.1 |
| Ambiente virtual | `.venv` | `.venv` recriado |
| Interface | Streamlit V1.1 (versão da aplicação) | Mesma interface |

O ambiente de destino utiliza arquitetura x86_64. A escolha do Python 3.12.13 manteve a mesma série de versões do ambiente original, reduzindo riscos de incompatibilidade sem substituir o Python nativo do Ubuntu.

## 3. Etapas executadas

| Etapa | Procedimento | Resultado |
|---|---|---|
| 1 | Diagnóstico do ambiente Ubuntu | Aprovado |
| 2 | Clonagem e verificação do repositório | Aprovado |
| 3 | Preparação do Pyenv e dependências de compilação | Aprovado |
| 4 | Instalação e validação do Python 3.12.13 | Aprovado |
| 5 | Criação do ambiente virtual isolado | Aprovado |
| 6 | Instalação das dependências do projeto | Aprovado |
| 7 | Importação das bibliotecas e carregamento dos modelos | Aprovado |
| 8 | Inicialização da interface Streamlit | Aprovado |
| 9 | Testes de regressão e validação final | Aprovado |

Resultado consolidado: **9/9 etapas concluídas**.

## 4. Procedimentos para reprodução do ambiente

### 4.1. Clonagem

```bash
git clone https://github.com/milhomemwilker/A_03_PNL.git
cd A_03_PNL
```

### 4.2. Python e ambiente virtual

Pré-requisitos: Pyenv configurado no terminal e dependências de compilação instaladas. Os comandos abaixo pressupõem uma instalação nova, sem `.venv` existente.

```bash
pyenv install -s 3.12.13
PYENV_VERSION=3.12.13 pyenv exec python -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip==26.3.1
```

O Pyenv permaneceu com a configuração global `system`. A versão do projeto foi selecionada explicitamente na criação do ambiente virtual, sem alterar o Python do sistema.

### 4.3. Dependências

```bash
python -m pip install --dry-run --only-binary=:all: -r requirements.txt
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
```

A resolução prévia das dependências foi aprovada. Foram instaladas as 83 dependências especificadas no arquivo de requisitos, totalizando 84 pacotes com o pip. A verificação retornou `No broken requirements found.`

| Biblioteca | Versão validada |
|---|---|
| pandas | 3.1.2 |
| NumPy | 2.5.5 |
| scikit-learn | 1.10.0 |
| SciPy | 1.18.1 |
| spaCy | 3.8.21 |
| pt_core_news_sm | 3.8.0 |
| NLTK | 3.10.4 |
| joblib | 1.6.0 |
| Streamlit | 1.68.0 |
| Matplotlib | 3.11.2 |
| seaborn | 0.13.2 |

### 4.4. Execução da aplicação

```bash
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Acesso local: http://127.0.0.1:8502. Para encerrar, pressione Ctrl+C e execute `deactivate`.

## 5. Intercorrências e soluções

| Ocorrência | Tratamento | Situação |
|---|---|---|
| Python nativo diferente do ambiente original | Instalação isolada do Python 3.12.13 via Pyenv | Resolvida |
| Dependências de compilação ausentes | Instalação de `libgdbm-dev` e `libzstd-dev` | Resolvida |
| Risco de incompatibilidade de bibliotecas | Resolução prévia e instalação de distribuições binárias; verificação com pip check | Nenhum conflito detectado |
| Porta 8501 ocupada pela interface anterior durante o desenvolvimento | Utilização da porta 8502, verificada como livre no Ubuntu | Resolvida |

A compilação do Python foi validada com os módulos ssl, sqlite3, bz2, lzma, ctypes, readline, dbm.gnu, tkinter e venv. O Python nativo permaneceu inalterado.

## 6. Integridade dos modelos e dados

Os três modelos foram carregados com sucesso. A validação tratou `InconsistentVersionWarning` do scikit-learn como erro e não detectou esse aviso. Não houve retreinamento.

Hashes SHA-256 conferidos:

```text
e9b7e89af24d03bd755be47efa01561119f4b17082638909a8daec531b9d887a  modelo_categoria.pkl
7cd5383889f35ff5964f0535cd4f0f89637b7112f21dca7ab6bc57257cef0092  modelo_responsavel.pkl
5186723fe08aeabbc690f3c406c7c207f439aae198e5061dbaa807f8653f7669  modelo_chamados.pkl
```

| Dataset | Registros sem cabeçalho |
|---|---:|
| dataset_chamados.csv | 3000 |
| dataset_chamados_com_responsavel.csv | 3000 |
| dataset_chamados_tratado.csv | 94 |

Os 12 arquivos definitivos da auditoria foram preservados: oito gráficos PNG, três arquivos CSV e um relatório TXT. A integridade do repositório e a ausência de alterações locais durante a migração foram verificadas pelo Git.

Arquivos pickle/joblib devem ser carregados somente quando provenientes de fontes confiáveis.

## 7. Testes de regressão da interface V1.1

Os testes foram executados manualmente no Ubuntu para verificar os comportamentos da interface, incluindo as correções BUG-006 e MEL-006.

| ID | Entrada ou ação | Comportamento esperado e observado | Resultado |
|---|---|---|---|
| R01 | `xyzabc qwerty zzzxxx` | Suspensão da classificação por vocabulário desconhecido, sem previsão ou orientação técnica | Aprovado |
| R02 | `Docker Desktop nao consegue iniciar` | Infraestrutura (35,67%) e Diego Santos (58,67%); alerta de incoerência e suspensão da orientação | Aprovado |
| R03 | `Servidor Nginx esta fora do ar` | Infraestrutura (82,67%) e Carla Mendes (85,67%); compatibilidade e orientação técnica exibidas | Aprovado |
| R04 | `Maria Silva informou que o servidor da Microsoft em Sao Paulo esta fora do ar` | Infraestrutura (74,33%) e Carla Mendes (78,67%); reconhecimento de Maria Silva (PER), Microsoft (ORG) e Sao Paulo (LOC) | Aprovado |
| R05 | Entrada contendo somente espaços | Solicitação de descrição válida, sem nova classificação ou incremento do contador | Aprovado |
| R06 | Botão Limpar histórico | Histórico removido, contador zerado e interface disponível para nova entrada | Aprovado |

**Resultado: 6/6 testes funcionais aprovados.** As porcentagens das previsões são saídas dos modelos, não probabilidades calibradas de acerto. A aprovação funcional não representa acurácia de classificação.

Observação: o contador inclui entradas não vazias cuja classificação foi suspensa. Diferenciar chamados recebidos de chamados classificados permanece como melhoria futura.

## 8. Controle de versão e evidências finais

Commit de referência da migração:

```text
432738ab286d88fed93ceaedf8bb7500846ab6d6
feat: implementa triagem de chamados com Random Forest e auditoria dos modelos
```

A branch `main` estava sincronizada com `origin/main`. A execução de `git fsck --full` foi concluída sem erros reportados. O diretório de trabalho estava limpo ao final da migração operacional, antes das alterações de documentação V0.6.0. A visibilidade pública do repositório também foi conferida.

| Indicador | Resultado |
|---|---|
| Etapas operacionais | 9/9 |
| Regressão funcional | 6/6 |
| Hashes dos modelos | 3/3 |
| Resultados definitivos da auditoria | 12/12 |
| Conflitos de dependências | Nenhum detectado |
| Retreinamento | Não realizado |
| Alterações de código durante a migração | Nenhuma |

## 9. Limitações e próximas etapas

- Revisar os comentários didáticos dos códigos Python.
- Consolidar o relatório de bugs e melhorias.
- Corrigir a reprodução da auditoria em uma clonagem nova: o script verifica um arquivo preliminar não publicado (`resultados/teste_matriz_confusao.png`), protege saídas existentes e necessita de revisão da portabilidade dos hashes entre sistemas com diferentes finais de linha.
- Diferenciar chamados recebidos e classificados no contador da interface.
- Ampliar a diversidade dos dados e realizar novas avaliações independentes antes de considerar uso corporativo.

Os resultados anteriores da auditoria permanecem inalterados: validação cruzada média de 94,68% e, nos 20 exemplos inéditos sintéticos, acurácia de 65% para categoria, 70% para responsável e 60% para ambas as previsões simultaneamente. Esses resultados não foram recalculados durante a migração e não constituem garantia de desempenho em produção.

## 10. Conclusão

A migração foi concluída com sucesso no ambiente Ubuntu avaliado. Foi possível executar a aplicação e utilizar os modelos treinados no Windows sem modificar o código, substituir o Python nativo ou realizar novo treinamento. A integridade dos modelos e a compatibilidade das dependências foram verificadas, e os seis testes de regressão foram aprovados.

Recomenda-se manter a versão V1 para fins acadêmicos, com supervisão humana, e prosseguir com as melhorias de documentação, reprodução da auditoria e qualidade dos dados antes de uma implantação corporativa.

Documentos complementares: [README.md](README.md) e [conclusao.txt](conclusao.txt).
