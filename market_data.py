"""Optional network provider. No downloads are made until explicitly requested."""
import pandas as pd
from analytics import monthly_from_prices

TICKERS=['SBIN.NS','BAJFINANCE.NS','TITAN.NS','HDFCBANK.NS','INFY.NS','RELIANCE.NS','NTPC.NS','ITC.NS','BEL.NS','FEDERALBNK.NS','MAHABANK.NS','SOUTHBANK.NS','PSB.NS','IDBI.NS','KTKBANK.NS']

def fetch_monthly(tickers, start, end):
    import yfinance as yf
    if not 2<=len(tickers)<=15: raise ValueError('Choose 2 to 15 tickers.')
    first=pd.Timestamp(start).to_period('M').start_time
    stop=pd.Timestamp(end).to_period('M').start_time
    now=pd.Timestamp.now(tz='Asia/Kolkata').tz_localize(None).to_period('M').start_time
    stop=min(stop,now)
    if stop<=first: raise ValueError('End month must follow start month.')
    raw=yf.download(tickers=list(tickers),start=(first-pd.offsets.MonthBegin(1)).strftime('%Y-%m-%d'),end=stop.strftime('%Y-%m-%d'),interval='1d',auto_adjust=True,progress=False,threads=False,timeout=15)
    if raw is None or raw.empty: raise ValueError('Yahoo Finance returned no data.')
    close=raw['Close']
    if isinstance(close,pd.Series): close=close.to_frame(name=tickers[0])
    if not set(tickers).issubset(close.columns): raise ValueError('One or more tickers unavailable.')
    result=monthly_from_prices(close[list(tickers)],stop)
    result=result.loc[result.index>=first]
    expected=pd.date_range(first,stop-pd.offsets.MonthBegin(1),freq='MS')
    if not result.index.equals(expected) or len(result)<12: raise ValueError('Incomplete requested monthly history; select another range or stock.')
    return result
