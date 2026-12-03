# %% get_bcb
import pandas as pd
from tenacity import wait_fixed, retry, stop_after_attempt

@retry(stop=stop_after_attempt(5), wait=wait_fixed(5))
def get_bcb(
            series: str | dict| pd.DataFrame | None = None, 
            start: str|None = None, 
            last:int|None=None, **kwargs
            ):

    import pandas as pd
    from bcb import sgs

    if (isinstance(series, pd.DataFrame)):

        series = (
                    series
                    .query("source == 'sgs'")
                    .astype({'code': int})
                )

        series = series.set_index('variable')['code'].to_dict()

    return sgs.get(series, start, last)

@retry(stop=stop_after_attempt(5), wait=wait_fixed(5))
def get_bcb_parallel(
            series: str | dict| pd.DataFrame | None = None, 
            start: str|None = None, 
            **kwargs
            ):

    import pandas as pd
    from bcb import sgs
    import asyncio

    if (isinstance(series, pd.DataFrame)):
        series = (
                    series
                    .query("source == 'sgs'")
                    .astype({'code': int})
                )
        series = series.set_index('variable')['code'].to_dict()

    if not series:
        return pd.DataFrame()

    try:
        # sgs.async_get é mais rápido, mas em algumas respostas da API
        # do SGS vem sem a coluna 'Date' e o pacote levanta KeyError.
        # Fallback para a versão síncrona evita quebrar o pipeline.
        bcb_series = asyncio.run(sgs.async_get(series, start=start))
    except Exception as exc:
        print(f"[WARNING] Fallback do SGS paralelo para get() após erro em async_get: {exc}")
        bcb_series = sgs.get(series, start=start)

    return bcb_series

