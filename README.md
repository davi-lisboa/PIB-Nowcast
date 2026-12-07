# PIB-Nowcast

Um modelo de Nowcasting para o Produto Interno Bruto (PIB) brasileiro utilizando Fatores Dinâmicos de Frequência Mista (Dynamic Factor Model M/Q). O objetivo deste projeto é estimar o PIB trimestral em tempo real à medida que novos indicadores mensais são divulgados.

## 🏗️ Arquitetura do Projeto

O pipeline do projeto foi construído para ser modular, automatizado e orientado a metadados (Data-Driven):

- `pib_nowcast/data/series_spec*.csv`: O arquivo mestre de especificação. Adicionar uma variável ao modelo requer apenas a inserção de uma linha neste arquivo informando código, fonte, blocos do fator dinâmico e ID da transformação de estacionaridade. Pode ter versões focadas em transformações mensais ou anuais.
- `pib_nowcast/utils/get_data.py`: Módulo responsável pelas coletas via APIs públicas (BCB/SGS, Ipeadata, IBGE/SIDRA).
- `pib_nowcast/utils/transformations/`:
  - `seas_adj.py`: Integração com o X-13ARIMA-SEATS para expurgo de sazonalidade.
  - `stationarity.py`: Bateria de testes de raiz unitária por consenso (ADF, KPSS, Phillips-Perron, DFGLS) para identificar a ordem de integração.
  - `transform_pipeline.py`: Registro com as rotinas de transformação (Log, Box-Cox, Diff, etc.), mapeadas por um `transformation_id` numérico.
- `pib_nowcast/utils/model_builder.py`: Centraliza a instanciação do `DynamicFactorMQ`, assegurando que todas as execuções usem a mesma arquitetura de fatores.
- `pib_nowcast/workflow/run_pipeline.py`: O orquestrador central. Ele compara as safras de dados (vintages), roda o ajuste sazonal, estacionariza e passa pelo Filtro de Kalman gerando forecasts e calculando o impacto (news) das divulgações.
- `pib_nowcast/workflow/backtest.py`: Módulo para avaliação de projeções pseudo-real-time (out-of-sample).

## ⚙️ Fluxo Atual (Pipeline)

1. **Configuração e Metadados:** Leitura do `series_spec*.csv`.
2. **Coleta de Vintages:** Extração da safra "Old" (salva localmente) e da safra "New" (coletada em tempo real).
3. **Tratamento:** Limpeza de sazonalidade via X-13 (quando não há restrição anual) e aplicação das transformações estabilizadoras e de variância (via wrapper `make_stationary`).
4. **Filtro de Kalman / Fator Dinâmico:** Estimação do modelo `DynamicFactorMQ` para extrair os componentes comuns e lidar com valores faltantes (ragged edges).
5. **Cálculo de Revisions e News:** Geração de impactos e decomposição dos efeitos das divulgações na projeção corrente.

Os históricos `impacts.xlsx`, `forecasts.xlsx`, `factors.xlsx` e `news_impacts.xlsx` mantêm uma única execução por dia. Se o pipeline rodar novamente no mesmo dia, os registros daquele dia são substituídos pelos da execução mais recente; os dias anteriores permanecem no histórico. Os impactos de notícias e forecasts são exportados para os quatro trimestres seguintes. A automação também versiona a base de dados atualizada para que a execução seguinte compare a safra mais recente, em vez de reprocessar uma base antiga.

Na especificação `ANNUAL`, o histórico de forecasts inclui YoY, nível do índice do PIB e QoQ dessazonalizado. O índice projetado é reconstruído a partir do YoY e do índice observado no mesmo trimestre do ano anterior; o QoQ SA é calculado após estender o índice e aplicar o X-13 multiplicativo com ARIMA `(0 1 2)(0 1 1)` e intervenções `TD`, `Easter[1]`, `LS2008.4` e `TC2020.2`. Os limites do QoQ SA combinam os limites adversos dos trimestres adjacentes.

## ▶️ Como rodar o pipeline

Use o ambiente gerenciado pelo uv para executar o pipeline do projeto:

```powershell
uv run python pib_nowcast/workflow/run_pipeline.py
```

Ou, no Windows PowerShell, com o atalho criado (se disponível):

```powershell
./scripts/run_pipeline.ps1
```

## ✅ Desafios Superados (Concluídos)

- [x] **Computar Forecasts:** Extração de projeção estruturada e consolidada gerada pelo modelo (Nowcast out-of-sample). 
- [x] **Computar News (Impacto das Revisões):** Implementação do algoritmo clássico de Nowcasting (e.g. Banbura et al. 2013) que lê o log de projeções e identifica "o quê" fez a expectativa do PIB subir ou descer, isolando o peso (*gain*) de cada divulgação de dados (presente em `utils/news.py` e integrado no pipeline).
- [x] **Avaliação e Backtesting:** Criação de módulo autônomo (`workflow/backtest.py`) para testes e simulações pseudo-real-time de target dates.
- [x] **Tuning Econométrico do Target:** Ajuste das restrições da série trimestral do PIB e consolidação dos hiperparâmetros (como `factor_orders` centralizado em `model_builder.py`) para garantir que o algoritmo *Expectation-Maximization* (EM) do `statsmodels` atinja convergência adequada.

## 🚀 Desafios à Frente (Próximos Passos)

- [ ] **Expansão de Variáveis:** Adicionar continuamente novos indicadores na especificação `series_spec.csv` (ex: mais variáveis de Mercado de Trabalho, Crédito, Comércio Exterior, Arrecadação) para garantir maior densidade para o Fator Global.
- [ ] **Automação em Nuvem:** Integrar o `run_pipeline.py` com o GitHub Actions, AWS, ou outra plataforma para rodar o Nowcast de forma automática com a frequência desejada (diária/semanal).
- [ ] **Dashboard Interativo:** Criar uma interface web (via Streamlit ou Dash) para permitir o acompanhamento mais visual das projeções, evolução dos fatores dinâmicos e transparência das *news*.
- [ ] **Tratamento Prévio Adicional:** Aprofundar melhorias na identificação de outliers e imputação inicial de dados extremos antes de submetê-los ao Filtro de Kalman.
- [ ] **Modelos Alternativos (Ensemble):** Integrar outros métodos preditivos (como abordagens de Machine Learning ou MIDAS) para trabalhar em paralelo, possibilitando avaliar e compor um *ensemble* de Nowcast.