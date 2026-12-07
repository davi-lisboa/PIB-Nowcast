import os
import pandas as pd
import datetime as dt

from statsmodels.tsa.x13 import x13_arima_analysis

from pib_nowcast.config import X13_PATH


FORECAST_HORIZON_QUARTERS = 4
ANNUAL_X13_RAWSPEC = """series{}
transform{function=auto}
regression{aictest=(td easter)}
pickmdl{
    method = best
    identify = all
    }
outlier{types= all}
forecast{
    maxlead=6
    maxback=0
    }"""


def _forecast_quarter_dates(first_forecast_date: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([
        first_forecast_date + pd.DateOffset(months=3 * quarter)
        for quarter in range(FORECAST_HORIZON_QUARTERS)
    ])


def _save_daily_history(
    daily_df: pd.DataFrame,
    save_to: str | os.PathLike[str] | None,
    run_date: dt.date,
    replace_same_day: bool = True,
) -> None:
    if save_to is None:
        return

    run_date = pd.Timestamp(run_date).normalize()
    if not daily_df.empty:
        run_dates = (
            pd.to_datetime(daily_df['update_date'], errors='raise')
            .dt.normalize()
            .dropna()
            .unique()
        )
        if len(run_dates) != 1 or run_dates[0] != run_date:
            raise ValueError(
                f"Expected all new rows to have update_date {run_date.date()}, "
                f"got {len(run_dates)} distinct dates."
            )

    if os.path.exists(save_to):
        history_df = pd.read_excel(save_to)
        if replace_same_day:
            history_dates = pd.to_datetime(
                history_df['update_date'], errors='raise'
            ).dt.normalize()
            history_df = history_df.loc[history_dates != run_date]
        final_df = pd.concat([history_df, daily_df], ignore_index=True)
    else:
        final_df = daily_df

    final_df.to_excel(save_to, index=False)


def get_news_impacts(
    news,
    save_to: str | os.PathLike[str] | None = None,
) -> None:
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

    _save_daily_history(impacts_df, save_to, today)
            
    return None


def get_new_forecasts(
    news, 
    new_model_res, 
    last_pib_date_timestamp, 
    next_pib_quarter_timestamp, 
    historical_pib_index: pd.DataFrame,
    save_to: str | os.PathLike[str] | None = None
) -> pd.DataFrame:
    """Extrai as projeções pontuais (mean) e intervalares (conf_int) e as salva historicamente."""
    today = dt.date.today()
    forecast_dates = _forecast_quarter_dates(next_pib_quarter_timestamp)
    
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
        .assign(**{'reference date': lambda df: pd.to_datetime(df['reference date'])})
        .loc[lambda df: pd.to_datetime(df['reference date']).isin(forecast_dates)]
    )

    # Gera intervalo de confiança iterando a função get_prediction no modelo recém atualizado
    # Filtra as estimativas da variável alvo para os quatro trimestres projetados
    new_interval_forecasts = (
        new_model_res
        .get_prediction(
                        start=last_pib_date_timestamp,
                        end=forecast_dates[-1],
                        dynamic=False,
                        information_set='predicted'
                        ) 
        .conf_int()
        .loc[forecast_dates, ['lower pib', 'upper pib']]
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
        .assign(**{'reference date': lambda df: pd.to_datetime(df['reference date'])})
    )

    # Acumula os forecasts QoQ para calcular os índices e taxas YoY em cada horizonte.
    qoq_forecasts = pd.concat([
        new_point_forecasts[['reference date', 'estimate', 'forecast']],
        new_interval_forecasts[['reference date', 'estimate', 'forecast']],
    ]).pivot(index='reference date', columns='estimate', values='forecast')

    historical_index = historical_pib_index['pib'].copy()
    historical_index.index = pd.to_datetime(historical_index.index)
    projected_indexes: dict[str, dict[pd.Timestamp, float]] = {
        estimate: {} for estimate in ('predicted_mean', 'lower', 'upper')
    }
    new_metrics_rows = []

    for forecast_date in forecast_dates:
        previous_date = forecast_date - pd.DateOffset(months=3)
        previous_indexes = {
            estimate: (
                projected_indexes[estimate][previous_date]
                if previous_date in projected_indexes[estimate]
                else historical_index.loc[previous_date]
            )
            for estimate in projected_indexes
        }
        yoy_base_index = historical_index.loc[
            forecast_date - pd.DateOffset(months=12)
        ]

        for estimate, previous_index in previous_indexes.items():
            index_forecast = previous_index * (
                1 + qoq_forecasts.loc[forecast_date, estimate] / 100
            )
            projected_indexes[estimate][forecast_date] = index_forecast
            new_metrics_rows.extend([
                {
                    'reference date': forecast_date,
                    'impacted variable': 'pib',
                    'forecast': index_forecast,
                    'update_date': today,
                    'estimate': estimate,
                    'type': 'index',
                },
                {
                    'reference date': forecast_date,
                    'impacted variable': 'pib',
                    'forecast': (index_forecast / yoy_base_index - 1) * 100,
                    'update_date': today,
                    'estimate': estimate,
                    'type': 'yoy',
                },
            ])

    new_metrics = pd.DataFrame(new_metrics_rows)

    # Unifica as estimativas pontuais e intervalares num mesmo formato tabular
    all_forecasts_df = pd.concat([new_point_forecasts, new_interval_forecasts, new_metrics], ignore_index=True)

    _save_daily_history(all_forecasts_df, save_to, today)
            
    return all_forecasts_df


def get_new_forecasts_annual(
    news,
    new_model_res,
    last_pib_date_timestamp,
    next_pib_quarter_timestamp,
    historical_pib_index: pd.DataFrame,
    save_to: str | os.PathLike[str] | None = None
) -> pd.DataFrame:
    """Extrai previsões YoY, índice e QoQ dessazonalizado para series_spec ANNUAL."""
    today = dt.date.today()
    forecast_dates = _forecast_quarter_dates(next_pib_quarter_timestamp)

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
        .assign(**{'reference date': lambda df: pd.to_datetime(df['reference date'])})
        .loc[lambda df: pd.to_datetime(df['reference date']).isin(forecast_dates)]
    )

    new_interval_forecasts = (
        new_model_res
        .get_prediction(
            start=last_pib_date_timestamp,
            end=forecast_dates[-1],
            dynamic=False,
            information_set='predicted'
        )
        .conf_int()
        .loc[forecast_dates, ['lower pib', 'upper pib']]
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
        .assign(**{'reference date': lambda df: pd.to_datetime(df['reference date'])})
    )

    yoy_forecasts = pd.concat([
        new_point_forecasts[['reference date', 'estimate', 'forecast']],
        new_interval_forecasts[['reference date', 'estimate', 'forecast']],
    ]).pivot(index='reference date', columns='estimate', values='forecast')

    missing_forecasts = forecast_dates.difference(yoy_forecasts.index)
    if not missing_forecasts.empty:
        raise ValueError(
            f"Missing annual PIB forecasts for: {missing_forecasts.strftime('%Y-%m-%d').tolist()}"
        )

    historical_index = historical_pib_index['pib'].dropna().copy()
    historical_index.index = pd.to_datetime(historical_index.index)
    historical_index = historical_index.sort_index()
    if historical_index.index.has_duplicates:
        raise ValueError("Historical PIB index contains duplicate dates.")

    yoy_base_dates = forecast_dates - pd.DateOffset(months=12)
    missing_history = yoy_base_dates.difference(historical_index.index)
    if not missing_history.empty:
        raise ValueError(
            "Historical PIB index is missing same-quarter bases for: "
            f"{missing_history.strftime('%Y-%m-%d').tolist()}"
        )

    projected_indexes: dict[str, pd.Series] = {}
    metric_rows = []
    for estimate in ('predicted_mean', 'lower', 'upper'):
        index_forecast = pd.Series(
            {
                forecast_date: historical_index.loc[
                    forecast_date - pd.DateOffset(months=12)
                ] * (1 + yoy_forecasts.loc[forecast_date, estimate] / 100)
                for forecast_date in forecast_dates
            },
            dtype=float,
        )
        projected_indexes[estimate] = index_forecast

        metric_rows.extend(
            {
                'reference date': forecast_date,
                'impacted variable': 'pib',
                'forecast': value,
                'update_date': today,
                'estimate': estimate,
                'type': 'index',
            }
            for forecast_date, value in index_forecast.items()
        )

        if (index_forecast <= 0).any():
            raise ValueError(
                f"PIB index forecast must be positive for the multiplicative X-13 model ({estimate})."
            )

    point_extended_index = pd.concat([
        historical_index,
        projected_indexes['predicted_mean'],
    ]).sort_index()
    if (point_extended_index <= 0).any():
        raise ValueError("PIB index must be positive for the multiplicative X-13 model.")

    sa_index = x13_arima_analysis(
        endog=point_extended_index,
        rawspec=ANNUAL_X13_RAWSPEC,
        x12path=str(X13_PATH),
    ).seasadj
    sa_index.index = pd.to_datetime(sa_index.index)
    seasonal_factors = point_extended_index / sa_index

    sa_forecasts = {
        estimate: index_forecast / seasonal_factors.loc[forecast_dates]
        for estimate, index_forecast in projected_indexes.items()
    }

    for estimate in ('predicted_mean', 'lower', 'upper'):
        # QoQ bounds use adverse combinations across adjacent quarters.
        previous_estimate = {
            'predicted_mean': 'predicted_mean',
            'lower': 'upper',
            'upper': 'lower',
        }[estimate]

        for forecast_date in forecast_dates:
            previous_date = forecast_date - pd.DateOffset(months=3)
            previous_sa_index = (
                sa_index.loc[previous_date]
                if previous_date not in forecast_dates
                else sa_forecasts[previous_estimate].loc[previous_date]
            )
            qoq_sa_forecast = (
                sa_forecasts[estimate].loc[forecast_date] / previous_sa_index - 1
            ) * 100
            metric_rows.append({
                'reference date': forecast_date,
                'impacted variable': 'pib',
                'forecast': qoq_sa_forecast,
                'update_date': today,
                'estimate': estimate,
                'type': 'qoq_sa',
            })

    new_metrics = pd.DataFrame(metric_rows)
    all_forecasts_df = pd.concat(
        [new_point_forecasts, new_interval_forecasts, new_metrics],
        ignore_index=True,
    )

    _save_daily_history(all_forecasts_df, save_to, today)

    return all_forecasts_df


def get_factors_history(
    model_res,
    save_to: str | os.PathLike[str] | None = None,
) -> None:
    """Combina fatores smoothed e filtered, formatando para longo e salvando historicamente."""
    today = dt.date.today()
    
    smoothed = model_res.factors.smoothed.reset_index().melt(id_vars=model_res.factors.smoothed.index.name or 'index', var_name='factor', value_name='value')
    smoothed['type'] = 'smoothed'
    
    filtered = model_res.factors.filtered.reset_index().melt(id_vars=model_res.factors.filtered.index.name or 'index', var_name='factor', value_name='value')
    filtered['type'] = 'filtered'
    
    factors_df = pd.concat([smoothed, filtered], ignore_index=True)
    factors_df = factors_df.rename(columns={model_res.factors.smoothed.index.name or 'index': 'reference date'})
    factors_df['update_date'] = today
    
    _save_daily_history(factors_df, save_to, today)



def get_impacts(
    news,
    specs: pd.DataFrame,
    save_to: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Extrai impactos de notícias e revisões, e salva o histórico.

    Parameters
    ----------
    news : object
        Objeto de atualização do modelo com detalhes de notícias e revisões.
    specs : pandas.DataFrame
        Especificações das variáveis, com coluna `variable` e coluna `factors`.
    save_to : str | None, optional
        Caminho do arquivo Excel para salvar o histórico de impactos. Se `None`, não salva.

    Returns
    -------
    pandas.DataFrame
        Impactos de notícias e revisões, com seus fatores. Se houver
        ``save_to``, o resultado também é salvo no histórico.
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
        .rename(columns={'impact date': 'reference date'})
        .assign(
            update_date=today,
            factor=lambda df: df['updated variable'].map(factors).fillna('Residuals'),
        )
    )

    revisions = (
        news.revision_details_by_impact
        .reset_index()
        .rename(columns={
            'impact date': 'reference date',
            'revised variable': 'updated variable',
            'revised': 'observed',
            'observed (prev)': 'forecast (prev)',
            'revision': 'news',
        })
        .assign(
            update_date=today,
            factor=lambda df: df['updated variable'].map(factors).fillna('Residuals'),
        )
    )
    grouped_revisions = revisions['updated variable'].eq('all prior revisions')
    revisions.loc[grouped_revisions, 'factor'] = 'Revisions'
    impacts = pd.concat([impacts, revisions], ignore_index=True)

    _save_daily_history(impacts, save_to, today, replace_same_day=False)

    return impacts