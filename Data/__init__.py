import pandas as pd
import datetime as dt


class ReadData():

    def __init__(self, ticker_list: list):
        self._tickers = ticker_list

    def __repr__(self):
        return 'ETF Data Reader'

    def read_ticker_data(self, ticker):
        data = pd.read_csv('Data/TestData/' + ticker + '.csv')
        data.DATETIME = pd.to_datetime(data.DATETIME, dayfirst=False)
        data.DATETIME = data.DATETIME.apply(lambda date: date.date())
        data.set_index(['DATETIME'], inplace=True)
        data.columns = [ticker]
        return data

    def read_adj_raw_price_series(self):

        if hasattr(self, '_all_data'):
            return self._all_data
        else:
            all_data = [self.read_ticker_data(ticker)
                        for ticker in self._tickers]

            data_frame = pd.DataFrame()
            for data in all_data:
                # print(data)
                data_frame = data_frame.join(data, how='outer')
            # print(data_frame)
        self._all_data = data_frame
        self._all_data.index = pd.DatetimeIndex(self._all_data.index)
        return self._all_data


    def get_monthly_candle(self):
        if hasattr(self, '_monthly_candle'):
            return self._monthly_candle
        else:
            data = self.read_adj_raw_price_series()
            monthly_candle = data.resample('ME').agg('last')
            self._monthly_candle = monthly_candle
            return self._monthly_candle
