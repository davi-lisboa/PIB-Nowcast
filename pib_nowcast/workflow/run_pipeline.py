# %% Configurações e Bibliotecas
import sys
import gc
import ast
import pandas as pd
import numpy as np
import datetime as dt
import matplotlib.pyplot as plt

from statsmodels.tsa.api import DynamicFactorMQ

from pib_nowcast.config import (
    SERIES_SPEC, LAST_DATA, DATA_DIR, START_DATE, 
    OUTLIER_THRESHOLD, RECESSIONS, MODEL_PARAMS_FILE, 
    FIG_DIR, SKIP_SEAS_ADJ
)
from pib_nowcast.utils.get_data import get_data, get_data_parallel
from pib_nowcast.utils.transformations import (
    seas_adj_stl_parallel, make_stationary, deflate, remove_outliers
)
from pib_nowcast.utils.news import (
    FORECAST_HORIZON_QUARTERS, get_impacts, get_new_forecasts, get_new_forecasts_annual,
    get_factors_history, get_news_impacts
)
from pib_nowcast.utils.plots import plot_factors, plot_factors_vs_pib
from pib_nowcast.utils.model_builder import build_dfm

# --- CONFIGURAÇÕES PADRÃO DO USUÁRIO ---
REFIT_MODEL = False
SAVE_PARAMS = True
EXPORT_RESULTS = True
UPDATE_BASE_DATA = True
FIT_START_DATE = '2002-01-01'
# ---------------------------------------

# %% Execução Principal
def main(
    refit: bool = REFIT_MODEL,
    save_params: bool = SAVE_PARAMS,
    export_results: bool = EXPORT_RESULTS,
    update_base_data: bool = UPDATE_BASE_DATA,
    fit_start_date: str = FIT_START_DATE,
):
    print("Iniciando pipeline de Nowcast...")

    ### Especifica caminho e primeira data
    specs_df = pd.read_csv(SERIES_SPEC, sep=';')
    start_date = START_DATE
    today = dt.date.today()

    # Coletas
    ## Dataset completo, última run
    old_full_data = pd.read_excel(LAST_DATA, sheet_name='full_dataset', index_col='Date', engine='openpyxl')

    ## Coleta dados mais recentes
    new_full_data = get_data_parallel(specs_df, start_date)

    #  Checks
    if len(old_full_data.columns) == len(new_full_data.columns):
        print(f"[INFO] Nº de colunas do dataset antigo e novo conferem: {len(old_full_data.columns)} colunas.") 

        if False in [x in old_full_data.columns for x in new_full_data]: # Testa presença de todos os dados mais recentes
            print(f"[WARNING] Há novas séries no dataset mais recente que não estavam no dataset antigo. Verifique se houve adição de novas séries.")
            sys.exit(1)

        elif False in [x in new_full_data.columns for x in old_full_data]: # Testa presença de todos os dados mais antigos
            print(f"[WARNING] Há séries no dataset antigo que não estão no dataset mais recente. Verifique se houve remoção de séries.")
            sys.exit(1)

        else:
            print(f"[INFO] Todos os dados do dataset antigo estão presentes no dataset mais recente. Prosseguindo com o processo.")
            new_full_data = new_full_data.reindex(columns=old_full_data.columns) # Reordenar colunas para garantir que a ordem seja a mesma do dataset antigo

    else:
        print(f"[WARNING] Nº de colunas do dataset antigo e novo NÃO conferem: {len(old_full_data.columns)} vs {len(new_full_data.columns)} colunas.")
        sys.exit(1)

    # display(new_full_data)

    #  Comparação
    if old_full_data.equals(new_full_data):
        print("Sem dados novos ou revisões, encerrando processso.")
        return {
        'database': new_full_data,
        'news': pd.read_excel(DATA_DIR / 'impacts.xlsx', engine='openpyxl'),
        'forecasts': pd.read_excel(DATA_DIR / 'forecasts.xlsx', engine='openpyxl'),
        'factors': pd.read_excel(DATA_DIR / 'factors.xlsx', engine='openpyxl'),
    }
    else:
        print("Houve atualização/revisão nos dados, prosseguindo com o processo.")

    # Tratamentos 
    ## -> Deflacionar valores nominais
    old_full_data_defl = deflate(old_full_data, specs_df)
    new_full_data_defl = deflate(new_full_data, specs_df)

    ## -> Ajuste sazonal
    if not SKIP_SEAS_ADJ:
        old_full_data_sa = seas_adj_stl_parallel(old_full_data_defl, specs_df)
        new_full_data_sa = seas_adj_stl_parallel(new_full_data_defl, specs_df)
    else:
        print('[INFO] SKIP_SEAS_ADJ=True -> pulando STL (spec ANNUAL, transformações YoY/sdiff12 já removem sazonalidade).')
        old_full_data_sa = old_full_data_defl.copy()
        new_full_data_sa = new_full_data_defl.copy()

    ## -> Estacionarização
    old_full_data_stat = make_stationary(old_full_data_sa, specs_df)
    new_full_data_stat = make_stationary(new_full_data_sa, specs_df)

    ## Filtro de data
    old_full_data_stat = old_full_data_stat.loc[fit_start_date:, :]
    new_full_data_stat = new_full_data_stat.loc[fit_start_date:, :]

    ## -> Remoção de Outliers
    old_full_data_stat = remove_outliers(old_full_data_stat, threshold=OUTLIER_THRESHOLD)
    new_full_data_stat = remove_outliers(new_full_data_stat, threshold=OUTLIER_THRESHOLD)

    #  Separar datas e dfs relevantes do PIB (Antes da Limpeza de Memória)
    ## Caso onde houve atualização do PIB
    if old_full_data['pib'].last_valid_index() < new_full_data['pib'].last_valid_index():
        pib_series = new_full_data[['pib']].dropna()
    else:
        pib_series = old_full_data[['pib']].dropna()

    last_pib_date_timestamp = pib_series.last_valid_index()
    next_pib_quarter_timestamp = last_pib_date_timestamp + pd.DateOffset(months=3)

    #  Limpeza de Memória
    del old_full_data_defl, new_full_data_defl, old_full_data_sa, new_full_data_sa
    gc.collect()

    #  Estimação do modelo com dados antigos
    factors = specs_df.set_index('variable')['factors'].to_dict()
    factors = {
        k: ast.literal_eval(v) if isinstance(v, str) else v
        for k, v in factors.items()
    }

    k_endog_monthly = min(new_full_data_stat.shape[1] - 1, 
                          specs_df.query("frequency == 'Monthly'").shape[0])

    old_model_base = build_dfm(
        endog_data=old_full_data_stat,
        k_endog_monthly=k_endog_monthly,
        factors=factors
    )

    if MODEL_PARAMS_FILE.exists() and not refit:
        print(f"[{dt.datetime.now().time()}] Carregando parâmetros do modelo de cache: {MODEL_PARAMS_FILE.name}")
        params = pd.read_csv(MODEL_PARAMS_FILE, index_col=0).squeeze("columns")
        old_model = old_model_base.smooth(params)
    else:
        print(f"[{dt.datetime.now().time()}] Treinando modelo completo (isso pode demorar)...")
        old_model = old_model_base.fit(
            disp=False,
            maxiter=120,
            tolerance=1e-5,
        )
        if save_params:
            old_model.params.to_csv(MODEL_PARAMS_FILE)
            print(f"[{dt.datetime.now().time()}] Parâmetros salvos em {MODEL_PARAMS_FILE.name}")

    # print(old_model.summary())

    # plot dos fatores com dados antigos
    # plot_factors(old_model, factor_type='both', show_recessions=True, save_fig=True)
    # plot_factors_vs_pib(old_model, pib_series=old_full_data_stat['pib'], save_fig=True)

    #  Estimação do modelo com novos dados
    new_model = old_model.apply(
        endog=new_full_data_stat,
        k_endog_monthly=k_endog_monthly,
    )

    # Plot dos fatores com novos dados
    # plot_factors(new_model, factor_type='both', show_recessions=True, save_fig=True)
    # plot_factors_vs_pib(new_model, pib_series=new_full_data_stat['pib'], save_fig=True)

    #  Estimar news
    news = new_model.news(
        comparison=old_model, 
        impacted_variable='pib', 
        start=next_pib_quarter_timestamp.strftime('%Y-%m-%d'),
        end=(
            next_pib_quarter_timestamp
            + pd.DateOffset(months=3 * (FORECAST_HORIZON_QUARTERS - 1))
        ).strftime('%Y-%m-%d'),
        comparison_type='previous',
        revisions_details_start=-12
    )
    print(news.summary())

    #  Impactos e forecasts
    forecasts_df = None
    if export_results:
        ## -> Salvar impactos no histórico
        get_impacts(news, specs=specs_df, save_to=DATA_DIR / 'impacts.xlsx')

        if not SKIP_SEAS_ADJ:
            ## -> Salvar novos forecasts no histórico (especificação MONTHLY - QoQ / Index / YoY derivados)
            forecasts_df = get_new_forecasts(
                news=news, 
                new_model_res=new_model, 
                last_pib_date_timestamp=last_pib_date_timestamp, 
                next_pib_quarter_timestamp=next_pib_quarter_timestamp, 
                historical_pib_index=pib_series,
                save_to=DATA_DIR / 'forecasts.xlsx'
            )
        else:
            ## -> Salvar novos forecasts no histórico (especificação ANNUAL - YoY direto)
            forecasts_df = get_new_forecasts_annual(
                news=news, 
                new_model_res=new_model, 
                last_pib_date_timestamp=last_pib_date_timestamp, 
                next_pib_quarter_timestamp=next_pib_quarter_timestamp, 
                historical_pib_index=pib_series,
                save_to=DATA_DIR / 'forecasts.xlsx'
            )

        get_factors_history(new_model, save_to=DATA_DIR / 'factors.xlsx')
        print("Resultados exportados.")

    #  Coeficientes de determinação
    # try:
    #     new_model.plot_coefficients_of_determination(method='individual', endog_labels=True, figsize=(24, 14))
    #     new_model.plot_coefficients_of_determination(method='joint', endog_labels=True, figsize=(24, 8))
    # except Exception as e:
    #     print(f"Não foi possível exibir coeficientes de determinação: {e}")

    # Atualizar base de dados
    if update_base_data:
        new_full_data.to_excel(LAST_DATA, sheet_name='full_dataset', engine='openpyxl')
        print(f"Base antiga sobrescrita com sucesso em {LAST_DATA.name}.")
    else:
        print("Base antiga não foi sobrescrita.")

    return {
        'database': new_full_data,
        'news': pd.read_excel(DATA_DIR / 'impacts.xlsx', engine='openpyxl'),
        'forecasts': pd.read_excel(DATA_DIR / 'forecasts.xlsx', engine='openpyxl'),
        'factors': pd.read_excel(DATA_DIR / 'factors.xlsx', engine='openpyxl'),
    }
# %% Run
if __name__ == '__main__':
    main(
    refit = REFIT_MODEL,
    save_params = SAVE_PARAMS,
    export_results = EXPORT_RESULTS,
    update_base_data = UPDATE_BASE_DATA,
    fit_start_date = FIT_START_DATE,
    )

