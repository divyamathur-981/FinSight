"""Daily close signals, next-open execution, long/cash only."""
import numpy as np
import pandas as pd

def fetch_daily(ticker,start,end):
    import yfinance as yf
    d=yf.download(ticker,start=str(start),end=str(pd.Timestamp(end)+pd.Timedelta(days=1))[:10],interval='1d',auto_adjust=True,progress=False,threads=False,timeout=20)
    if isinstance(d.columns,pd.MultiIndex): d.columns=d.columns.get_level_values(0)
    return d

def backtest(raw, mode='MA crossover', fast=12,slow=26,macd_fast=12,macd_slow=26,signal=9,rsi_period=14,buy_rsi=70,sell_rsi=30,volume_period=20,volume_factor=.7,capital=100000,cost=.001,stop=.05,take=.10):
    if not (0<fast<slow and 0<macd_fast<macd_slow and 0<=sell_rsi<buy_rsi<=100 and capital>0 and 0<=cost<1 and 0<=stop<1 and take>=0): raise ValueError('Invalid strategy settings.')
    d=raw[['Open','Close','Volume']].dropna().sort_index().copy()
    if d.index.has_duplicates or (d[['Open','Close']]<=0).any().any() or (d.Volume<0).any(): raise ValueError('Invalid daily prices.')
    if len(d)<max(slow,macd_slow+signal,rsi_period,volume_period)+2: raise ValueError('Insufficient daily history for indicators.')
    c=d.Close; d['Fast MA']=c.rolling(fast).mean(); d['Slow MA']=c.rolling(slow).mean(); d['MACD']=c.ewm(span=macd_fast,adjust=False).mean()-c.ewm(span=macd_slow,adjust=False).mean(); d['MACD signal']=d.MACD.ewm(span=signal,adjust=False).mean(); delta=c.diff(); g=delta.clip(lower=0).ewm(com=rsi_period-1,min_periods=rsi_period).mean(); l=(-delta.clip(upper=0)).ewm(com=rsi_period-1,min_periods=rsi_period).mean(); d['RSI']=(100-100/(1+g/l)).where((g+l)>0,50); d['Volume MA']=d.Volume.rolling(volume_period).mean(); a=d['Fast MA'] if mode=='MA crossover' else c; b=d['Slow MA']; vol=d.Volume>d['Volume MA']*volume_factor
    buy=(a.shift()<=b.shift())&(a>b)&(d.MACD>d['MACD signal'])&(d.RSI<buy_rsi)&vol; sell=(a.shift()>=b.shift())&(a<b)&(d.MACD<d['MACD signal'])&(d.RSI>sell_rsi)&vol; d['Signal']=np.select([buy,sell],[1,-1],0)
    cash=capital; shares=0.; entry=0.; pending=None; ledger=[]; equity=[]
    for date,row in d.iterrows():
        price=row.Open
        if pending=='BUY' and shares==0:
            shares=cash/(price*(1+cost)); fee=shares*price*cost; cash=0.; entry=price; ledger.append([date,'BUY',price,shares,fee,'Signal'])
        elif pending and pending!='BUY' and shares>0:
            fee=shares*price*cost; cash=shares*price-fee; ledger.append([date,'SELL',price,shares,fee,pending]); shares=0.
        pending=None
        if shares>0:
            if stop and row.Close<=entry*(1-stop): pending='Stop loss'
            elif take and row.Close>=entry*(1+take): pending='Take profit'
            elif row.Signal==-1: pending='Signal'
        elif row.Signal==1: pending='BUY'
        equity.append(cash+shares*row.Close)
    d['Strategy equity']=equity; d['Buy & hold']=capital/(d.Open.iloc[0]*(1+cost))*d.Close
    trades=pd.DataFrame(ledger,columns=['Date','Action','Execution price','Shares','Fee','Reason']); return d,trades
