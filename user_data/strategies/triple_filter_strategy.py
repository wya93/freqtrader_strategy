"""Triple Filter Strategy for Freqtrade.

This module implements an Alexander Elder inspired triple screen strategy that
uses a higher timeframe trend filter, a base timeframe oscillator, and
intra-timeframe triggers for entries and exits.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Dict

import numpy as np
import pandas as pd
import talib.abstract as ta

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, merge_informative_pair


class TripleFilterStrategy(IStrategy):
    """Alexander Elder style triple filter strategy."""

    timeframe = "1h"
    informative_timeframe = "4h"

    process_only_new_candles = True
    startup_candle_count = 210

    minimal_roi = {
        "0": 0.05,
        "60": 0.03,
        "180": 0.015,
        "480": 0
    }

    stoploss = -0.1
    trailing_stop = False

    use_exit_signal = True
    exit_profit_only = False
    ignore_buying_expired_candle_after = timedelta(minutes=120)

    plot_config = {
        "main_plot": {
            "ema_fast": {"color": "orange"},
            "ema_slow": {"color": "blue"},
        },
        "subplots": {
            "Stoch": {
                "stoch_k": "green",
                "stoch_d": "red",
            },
            "ADX": {
                "adx": "purple",
            },
        },
    }

    @property
    def protections(self) -> list[Dict[str, object]]:
        return [
            {
                "method": "CooldownPeriod",
                "stop_duration_candles": 2,
            },
            {
                "method": "StoplossGuard",
                "lookback_period_candles": 48,
                "trade_limit": 2,
                "stop_duration_candles": 12,
            },
        ]

    def informative_pairs(self):
        return [(pair, self.informative_timeframe) for pair in self.dp.current_whitelist()] if self.dp else []

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        if dataframe.empty:
            return dataframe

        informative = None
        if self.dp:
            informative = self.dp.get_pair_dataframe(pair=metadata["pair"], timeframe=self.informative_timeframe)

        if informative is not None and not informative.empty:
            informative["ema_trend"] = ta.EMA(informative, timeperiod=200)
            informative["adx"] = ta.ADX(informative)
            informative = informative[["close", "ema_trend", "adx"]]

            dataframe = merge_informative_pair(dataframe, informative, self.timeframe, self.informative_timeframe, ffill=True)
            dataframe["trend_up"] = dataframe[f"close_{self.informative_timeframe}"] > dataframe[f"ema_trend_{self.informative_timeframe}"]
            dataframe["trend_strength"] = dataframe[f"adx_{self.informative_timeframe}"]
        else:
            dataframe["trend_up"] = False
            dataframe["trend_strength"] = 0

        dataframe["ema_fast"] = ta.EMA(dataframe, timeperiod=21)
        dataframe["ema_slow"] = ta.EMA(dataframe, timeperiod=55)
        dataframe["ema_anchor"] = ta.EMA(dataframe, timeperiod=200)

        stoch = ta.STOCH(dataframe)
        dataframe["stoch_k"] = stoch[0]
        dataframe["stoch_d"] = stoch[1]

        dataframe["atr"] = ta.ATR(dataframe, timeperiod=14)
        dataframe["adx"] = ta.ADX(dataframe)

        dataframe["higher_high"] = dataframe["high"].rolling(window=3).max()
        dataframe["lower_low"] = dataframe["low"].rolling(window=3).min()

        return dataframe

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe.loc[:, "enter_long"] = 0
        dataframe.loc[:, "enter_tag"] = None

        dataframe.loc[
            (
                dataframe["trend_up"]
                & (dataframe["trend_strength"] > 20)
                & (dataframe["stoch_k"] < 25)
                & (dataframe["stoch_k"] > dataframe["stoch_d"])
                & (dataframe["close"] > dataframe["ema_fast"])
                & (dataframe["close"] > dataframe["ema_slow"])
                & (dataframe["close"] > dataframe["ema_anchor"] * 0.98)
            ),
            ["enter_long", "enter_tag"],
        ] = (1, "TripleFilterLong")

        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe.loc[:, "exit_long"] = 0
        dataframe.loc[:, "exit_tag"] = None

        dataframe.loc[
            (
                (dataframe["stoch_k"] > 80)
                & (dataframe["stoch_k"] < dataframe["stoch_d"])
            )
            | (
                dataframe["close"] < dataframe["ema_slow"]
            ),
            ["exit_long", "exit_tag"],
        ] = (1, "TripleFilterExit")

        return dataframe

    def custom_stoploss(self, pair: str, trade: Trade, current_time: pd.Timestamp, current_rate: float, current_profit: float, **kwargs) -> float:
        if not self.dp:
            return self.stoploss

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return self.stoploss

        last_candle = dataframe.iloc[-1]
        atr = last_candle.get("atr", np.nan)
        if np.isnan(atr) or atr == 0:
            return self.stoploss

        dynamic_stop = max(self.stoploss, -1 * (atr / last_candle["close"]))
        return dynamic_stop
