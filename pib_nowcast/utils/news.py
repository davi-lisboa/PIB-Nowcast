import os
import pandas as pd
import datetime as dt

def get_news_impacts(news, save_to: str | None = None) -> None:
    """Extrai os impactos (news) de uma dada atualização de modelo e os salva historicamente."""
    today = dt.date.today()

    # 1. get_impacts() retorna um DataFrame MultiIndexado com a decomposição do modelo.
    # 2. reset_index() remove os índices para transformá-los em colunas comuns.
    # 3. droplevel(1, axis=1) limpa a hierarquia de colunas indesejada do statsmodels.
    # 4. melt() pivota a tabela, transformando as variáveis (que estavam em colunas) em linhas.
    # 5. assign(update_date) fixa a data da rodada do nowcast atual.
    impacts_df = (
        news
        .get_impacts()
        .reset_index()
        .droplevel(level=1, axis=1)
        .melt(id_vars=['update date', 'updated variable'])
        .rename(columns={
                        'value': 'impact',
                        'update date': 'reference date'
                        })
        .assign(update_date=today)
    )

    if save_to:
        if os.path.exists(save_to):
            # Se já existir um histórico, carrega, anexa e sobrescreve
            history_df = pd.read_excel(save_to)
            final_df = pd.concat([history_df, impacts_df], ignore_index=True)
            final_df.to_excel(save_to, index=False)
        else:
            # Primeiro arquivo
            impacts_df.to_excel(save_to, index=False)
            
    return None


def get_new_forecasts(
    news, 
    new_model_res, 
    last_pib_date_timestamp, 
    next_pib_quarter_timestamp, 
    historical_pib_index: pd.DataFrame,
    save_to: str | None = None
) -> pd.DataFrame:
    """Extrai as projeções pontuais (mean) e intervalares (conf_int) e as salva historicamente."""
    today = dt.date.today()
    
    # Extrai do objeto news do statsmodels apenas a previsão média pontual ('estimate (new)')
    # Renomeia colunas para manter compatibilidade com o formato de arquivo de forecasts
    new_point_forecasts = (
        news
        .impacts
        [['estimate (new)']]
        .reset_index()
        .assign(
            update_date=today,
            estimate='predicted_mean',
            type = 'qoq'
            )
        .rename(columns={
            'impact date': 'reference date',
            'estimate (new)': 'forecast'
        })
    )

    # Gera intervalo de confiança iterando a função get_prediction no modelo recém atualizado
    # Filtra apenas a estimativa da variável alvo para a data do próximo PIB
    new_interval_forecasts = (
        new_model_res
        .get_prediction(
                        start=last_pib_date_timestamp,
                        end=next_pib_quarter_timestamp,
                        dynamic=False,
                        information_set='predicted'
                        ) 
        .conf_int()
        .loc[[next_pib_quarter_timestamp], ['lower pib', 'upper pib']]
        .reset_index()
        .rename(columns={
            'index': 'reference date',
            'Date': 'reference date',
            'lower pib': 'lower',
            'upper pib': 'upper',
        })
        .melt(id_vars='reference date', var_name='estimate', value_name='forecast')
        .assign(
            **{
                'impacted variable': 'pib',
                'update_date': today,
                'type': 'qoq'
            }
        )
    )

    # Calcula projeção de Índice e YoY%
    qoq_mean = new_point_forecasts['forecast'].iloc[0]
    qoq_lower = new_interval_forecasts.loc[new_interval_forecasts['estimate'] == 'lower', 'forecast'].iloc[0]
    qoq_upper = new_interval_forecasts.loc[new_interval_forecasts['estimate'] == 'upper', 'forecast'].iloc[0]
    
    # Índice histórico
    i_t = historical_pib_index['pib'].iloc[-1]
    i_t_minus_3 = historical_pib_index['pib'].iloc[-4]
    
    # Novas projeções de Índice
    index_mean = i_t * (1 + qoq_mean / 100)
    index_lower = i_t * (1 + qoq_lower / 100)
    index_upper = i_t * (1 + qoq_upper / 100)
    
    # Novas projeções de YoY%
    yoy_mean = (index_mean / i_t_minus_3 - 1) * 100
    yoy_lower = (index_lower / i_t_minus_3 - 1) * 100
    yoy_upper = (index_upper / i_t_minus_3 - 1) * 100
    
    new_metrics = pd.DataFrame([
        {'reference date': next_pib_quarter_timestamp, 'impacted variable': 'pib', 'forecast': index_mean, 'update_date': today, 'estimate': 'predicted_mean', 'type': 'index'},
        {'reference date': next_pib_quarter_timestamp, 'impacted variable': 'pib', 'forecast': index_lower, 'update_date': today, 'estimate': 'lower', 'type': 'index'},
        {'reference date': next_pib_quarter_timestamp, 'impacted variable': 'pib', 'forecast': index_upper, 'update_date': today, 'estimate': 'upper', 'type': 'index'},
        {'reference date': next_pib_quarter_timestamp, 'impacted variable': 'pib', 'forecast': yoy_mean, 'update_date': today, 'estimate': 'predicted_mean', 'type': 'yoy'},
        {'reference date': next_pib_quarter_timestamp, 'impacted variable': 'pib', 'forecast': yoy_lower, 'update_date': today, 'estimate': 'lower', 'type': 'yoy'},
        {'reference date': next_pib_quarter_timestamp, 'impacted variable': 'pib', 'forecast': yoy_upper, 'update_date': today, 'estimate': 'upper', 'type': 'yoy'},
    ])

    # Unifica as estimativas pontuais e intervalares num mesmo formato tabular
    all_forecasts_df = pd.concat([new_point_forecasts, new_interval_forecasts, new_metrics], ignore_index=True)

    if save_to:
        if os.path.exists(save_to):
            # Histórico existe
            history_df = pd.read_excel(save_to)
            final_df = pd.concat([history_df, all_forecasts_df], ignore_index=True)
            final_df.to_excel(save_to, index=False)
        else:
            all_forecasts_df.to_excel(save_to, index=False)
            
    return all_forecasts_df


def get_new_forecasts_annual(
    news,
    new_model_res,
    last_pib_date_timestamp,
    next_pib_quarter_timestamp,
    save_to: str | None = None
) -> pd.DataFrame:
    """Extrai previsões YoY para series_spec ANNUAL e salva historicamente."""
    today = dt.date.today()

    new_point_forecasts = (
        news
        .impacts
        [['estimate (new)']]
        .reset_index()
        .assign(
            update_date = today,
            estimate='predicted_mean',
            type = 'yoy'
        )
        .rename(columns={
            'impact date': 'reference date',
            'estimate (new)': 'forecast'
        })
    )

    new_interval_forecasts = (
        new_model_res
        .get_prediction(
            start=last_pib_date_timestamp,
            end=next_pib_quarter_timestamp,
            dynamic=False,
            information_set='predicted'
        )
        .conf_int()
        .loc[[next_pib_quarter_timestamp], ['lower pib', 'upper pib']]
        .reset_index()
        .rename(columns={
            'index': 'reference date',
            'Date': 'reference date',
            'lower pib': 'lower',
            'upper pib': 'upper',
        })
        .melt(id_vars='reference date', var_name='estimate', value_name='forecast')
        .assign(**{
            'impacted variable': 'pib',
            'update_date': today,
            'type': 'yoy'
        })
    )

    all_forecasts_df = pd.concat([new_point_forecasts, new_interval_forecasts], ignore_index=True)

    if save_to:
        if os.path.exists(save_to):
            history_df = pd.read_excel(save_to)
            final_df = pd.concat([history_df, all_forecasts_df], ignore_index=True)
            final_df.to_excel(save_to, index=False)
        else:
            all_forecasts_df.to_excel(save_to, index=False)

    return all_forecasts_df


def get_factors_history(model_res, save_to: str | None = None) -> None:
    """Combina fatores smoothed e filtered, formatando para longo e salvando historicamente."""
    today = dt.date.today()
    
    smoothed = model_res.factors.smoothed.reset_index().melt(id_vars=model_res.factors.smoothed.index.name or 'index', var_name='factor', value_name='value')
    smoothed['type'] = 'smoothed'
    
    filtered = model_res.factors.filtered.reset_index().melt(id_vars=model_res.factors.filtered.index.name or 'index', var_name='factor', value_name='value')
    filtered['type'] = 'filtered'
    
    factors_df = pd.concat([smoothed, filtered], ignore_index=True)
    factors_df = factors_df.rename(columns={model_res.factors.smoothed.index.name or 'index': 'reference date'})
    factors_df['update_date'] = today
    
    if save_to:
        if os.path.exists(save_to):
            history_df = pd.read_excel(save_to)
            final_df = pd.concat([history_df, factors_df], ignore_index=True)
            final_df.to_excel(save_to, index=False)
        else:
            factors_df.to_excel(save_to, index=False)



def get_impacts(news, specs, save_to: str | None = None) -> None:
    """Extrai os impactos de notícias do modelo e salva o histórico.

    Parameters
    ----------
    news : object
        Objeto de atualização do modelo contendo o atributo `details_by_impact`.
    specs : pandas.DataFrame
        Especificações das variáveis, com coluna `variable` e coluna `factors`.
    save_to : str | None, optional
        Caminho do arquivo Excel para salvar o histórico de impactos. Se `None`, não salva.

    Returns
    -------
    None
        A função grava o resultado em arquivo quando `save_to` é fornecido.
    """

    import ast
    import pandas as pd
    import datetime as dt

    today = dt.date.today()

    factors = specs.set_index('variable')['factors'].to_dict()
    factors = {
                k: ast.literal_eval(v) if isinstance(v, str) else v
                for k, v in factors.items()
            }
    factors = {k: v[1] for k, v in factors.items()}

    impacts = (
            news
            .details_by_impact
            .droplevel(level=[1, 2], axis=0)
            .reset_index()
            .rename(
                    columns = {'impact date': 'reference date'}
                    )
            .assign(
                    update_date = today,
                    factor = lambda df: df['updated variable'].map(factors).fillna('Residuals')
                    )
          )

    if save_to:
            if os.path.exists(save_to):
                # Se já existir um histórico, carrega, anexa e sobrescreve
                history_df = pd.read_excel(save_to)
                final_df = pd.concat([history_df, impacts], ignore_index=True)
                final_df.to_excel(save_to, index=False)
            else:
                # Primeiro arquivo
                impacts.to_excel(save_to, index=False)
                
    return impacts