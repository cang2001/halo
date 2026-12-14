import numpy as np
import pandas as pd
from check_benchmarks import spy_panel


def test_spy_labels_follow_the_trading_calendar_and_vix_precedes_the_origin(tmp_path):
    dates = pd.bdate_range("2016-12-01", periods=40)
    values = np.arange(1.0, 41.0)
    spy = pd.DataFrame({"DT": dates, "RV5": values, "RQ5": values**2}).drop(index=26)
    spy.to_csv(tmp_path / "spy.csv", index=False)
    vix = pd.DataFrame({"DATE": dates, "CLOSE": 100 + values})
    vix.to_csv(tmp_path / "vix.csv", index=False)

    panel = spy_panel(tmp_path / "spy.csv", tmp_path / "vix.csv")
    forecast = panel.loc[dates[25]]
    assert forecast.target == values[25]
    assert forecast.daily == forecast.root_rq == values[24]
    assert forecast.weekly == values[20:25].mean()
    assert forecast.monthly == values[3:25].mean()
    assert forecast.prior_vix_squared == (100 + values[23]) ** 2
    assert forecast.interaction == values[24] ** 2
    assert dates[26] not in panel.index
    assert dates[27] not in panel.index
