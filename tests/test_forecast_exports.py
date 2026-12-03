import unittest

import pandas as pd

from pib_nowcast.utils.news import get_new_forecasts, get_new_forecasts_annual


class FakeNews:
    def __init__(self, dates: pd.DatetimeIndex) -> None:
        self.impacts = pd.DataFrame(
            {'estimate (new)': [1.0, 2.0, 3.0, 4.0]},
            index=pd.MultiIndex.from_arrays(
                [dates, ['pib'] * len(dates)],
                names=['impact date', 'impacted variable'],
            ),
        )


class FakePrediction:
    def __init__(self, dates: pd.DatetimeIndex) -> None:
        self.dates = dates

    def conf_int(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                'lower pib': [0.5, 1.5, 2.5, 3.5],
                'upper pib': [1.5, 2.5, 3.5, 4.5],
            },
            index=self.dates,
        )


class FakeModel:
    def __init__(self, dates: pd.DatetimeIndex) -> None:
        self.dates = dates
        self.prediction_end = None

    def get_prediction(self, *, end: pd.Timestamp, **kwargs) -> FakePrediction:
        self.prediction_end = end
        return FakePrediction(self.dates)


class ForecastExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.historical_dates = pd.date_range('2024-01-01', periods=5, freq='QS')
        self.last_pib_date = self.historical_dates[-1]
        self.forecast_dates = pd.date_range(
            self.last_pib_date + pd.DateOffset(months=3),
            periods=4,
            freq='QS',
        )
        self.news = FakeNews(self.forecast_dates)
        self.model = FakeModel(self.forecast_dates)
        self.historical_pib_index = pd.DataFrame(
            {'pib': [100.0, 101.0, 102.0, 103.0, 104.0]},
            index=self.historical_dates,
        )

    def test_quarterly_export_covers_four_quarters_and_compounds_index(self) -> None:
        forecasts = get_new_forecasts(
            self.news,
            self.model,
            self.last_pib_date,
            self.forecast_dates[0],
            self.historical_pib_index,
        )

        self.assertEqual(self.model.prediction_end, self.forecast_dates[-1])
        self.assertEqual(forecasts['reference date'].nunique(), 4)
        self.assertEqual(forecasts['type'].value_counts().to_dict(), {
            'qoq': 12,
            'index': 12,
            'yoy': 12,
        })

        fourth_index = forecasts.loc[
            (forecasts['reference date'] == self.forecast_dates[-1])
            & (forecasts['type'] == 'index')
            & (forecasts['estimate'] == 'predicted_mean'),
            'forecast',
        ].iloc[0]
        expected_index = 104 * 1.01 * 1.02 * 1.03 * 1.04
        self.assertAlmostEqual(fourth_index, expected_index)

    def test_annual_export_covers_four_quarters(self) -> None:
        forecasts = get_new_forecasts_annual(
            self.news,
            self.model,
            self.last_pib_date,
            self.forecast_dates[0],
        )

        self.assertEqual(self.model.prediction_end, self.forecast_dates[-1])
        self.assertEqual(forecasts['reference date'].nunique(), 4)
        self.assertEqual(forecasts['type'].value_counts().to_dict(), {'yoy': 12})
        self.assertEqual(
            forecasts.loc[forecasts['estimate'] == 'predicted_mean'].shape[0],
            4,
        )


if __name__ == '__main__':
    unittest.main()
