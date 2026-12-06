import json, math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf

TICKER = "IWMO.MI"

def clean(a):
    return [None if pd.isna(x) or not np.isfinite(float(x)) else round(float(x), 6) for x in a]

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()

def kama(close, er_period=10, fast=2, slow=30):
    x=close.to_numpy(dtype=float); out=np.full(len(x), np.nan)
    f=2/(fast+1); sl=2/(slow+1); prev=np.nan
    for i in range(len(x)):
        if i < er_period:
            prev=x[i]
            continue
        change=abs(x[i]-x[i-er_period])
        volatility=np.abs(np.diff(x[i-er_period:i+1])).sum()
        er=change/volatility if volatility else 0.0
        sc=(er*(f-sl)+sl)**2
        prev=x[i] if not np.isfinite(prev) else prev+sc*(x[i]-prev)
        out[i]=prev
    return pd.Series(out,index=close.index)

def rsi(close,n=14):
    d=close.diff(); gain=d.clip(lower=0); loss=-d.clip(upper=0)
    ag=gain.ewm(alpha=1/n,min_periods=n,adjust=False).mean()
    al=loss.ewm(alpha=1/n,min_periods=n,adjust=False).mean()
    rs=ag/al.replace(0,np.nan)
    return 100-100/(1+rs)

def calc_stats(ret, position):
    strat=ret.fillna(0)*position.shift(1).fillna(0)
    eq=(1+strat).cumprod()
    years=max(len(strat)/252,0.1)
    cagr=(eq.iloc[-1]**(1/years)-1)*100 if eq.iloc[-1]>0 else -100
    dd=(eq/eq.cummax()-1).min()*100
    vol=strat.std()*np.sqrt(252)
    sharpe=(strat.mean()*252/vol) if vol and np.isfinite(vol) else 0
    return {"cagr_pct":round(cagr,2),"max_drawdown_pct":round(float(dd),2),"sharpe":round(float(sharpe),2),"exposure_pct":round(float(position.mean()*100),1)}

def main():
    df=yf.download(TICKER,start="2014-01-01",interval="1d",auto_adjust=True,progress=False)
    if df.empty: raise RuntimeError("Yahoo Finance non ha restituito dati.")
    if isinstance(df.columns,pd.MultiIndex): df.columns=df.columns.get_level_values(0)
    df=df[["Open","High","Low","Close","Volume"]].dropna(subset=["Open","High","Low","Close"])
    df["Volume"]=df["Volume"].fillna(0)
    c=df.Close; h=df.High; l=df.Low
    df["ma38"]=c.rolling(38).mean(); df["ma200"]=c.rolling(200).mean()
    df["kama10"]=kama(c,10,2,30); df["kama_fast"]=kama(c,10,2,5); df["kama_slow"]=kama(c,10,2,30)
    df["roc63"]=c.pct_change(63)*100; df["roc126"]=c.pct_change(126)*100
    df["rsi14"]=rsi(c,14)
    macd=ema(c,12)-ema(c,26); signal=ema(macd,9)
    df["macd"]=macd; df["macd_signal"]=signal
    df["donchian_high"]=h.rolling(20).max().shift(1); df["donchian_low"]=l.rolling(20).min().shift(1)
    df["kamal5_buy"]=c>h.shift(1).rolling(5).max()
    df["kamal5_sell"]=c<l.shift(1).rolling(5).min()
    df["kamal5_signal"]=np.where(df.kamal5_buy,"BUY",np.where(df.kamal5_sell,"SELL",""))
    df["trend_signal"]=((c>df.ma200)&(df.ma38>df.ma200)).astype(int)
    df["momentum_signal"]=((df.roc63>0)&(df.roc126>0)).astype(int)
    df["kama_signal"]=(df.kama_fast>df.kama_slow).astype(int)
    df["macd_signal_flag"]=(macd>signal).astype(int)
    df["breakout_signal"]=(c>df.donchian_high).astype(int)
    # Score 0-100; RSI contributes a neutral zone around 50, not an overbought sell trigger.
    df["score"]=100*(.30*df.trend_signal+.25*df.momentum_signal+.20*df.kama_signal+.15*df.macd_signal_flag+.10*(df.rsi14>50).astype(int))
    valid=df[["ma200","roc63","roc126","kama_fast","kama_slow","rsi14","macd","macd_signal"]].notna().all(axis=1)
    df.loc[~valid,"score"]=np.nan
    conditions=[df.score>=75,df.score>=60,df.score>=45,df.score>=30]
    choices=["BUY","ACCUMULA","MANTIENI","RIDUCI"]
    df["decision"]=np.select(conditions,choices,default="VENDI")
    df.loc[~valid,"decision"]="N/D"
    # Conservative long-only backtests. Signals formed at close, applied from next session.
    ret=c.pct_change()
    positions={
      "Trend MA38/200":df.trend_signal.astype(float),
      "Momentum ROC63/126":df.momentum_signal.astype(float),
      "KAMA Fast/Slow":df.kama_signal.astype(float),
      "Composite score >=60":(df.score>=60).astype(float)
    }
    stats={name:calc_stats(ret,pos) for name,pos in positions.items()}
    buyhold=calc_stats(ret,pd.Series(1.0,index=df.index))
    last=df.iloc[-1]
    cols=["Open","High","Low","Close","Volume","ma38","ma200","kama10","kama_fast","kama_slow","roc63","roc126","rsi14","macd","macd_signal","donchian_high","donchian_low","score","decision"]
    records=[]
    for ix,row in df.iterrows():
        item={"date":ix.strftime("%Y-%m-%d")}
        for col in cols:
            val=row[col]
            item[col.lower()]=None if pd.isna(val) or not np.isfinite(float(val)) else (round(float(val),4) if col!="Volume" else int(val))
        item["trend_signal"]=int(row.trend_signal); item["momentum_signal"]=int(row.momentum_signal)
        item["kama_signal"]=int(row.kama_signal); item["macd_signal_flag"]=int(row.macd_signal_flag)
        item["breakout_signal"]=int(row.breakout_signal); item["kamal5_signal"]=str(row.kamal5_signal)
        records.append(item)
    now=datetime.now(ZoneInfo("Europe/Rome"))
    out={"ticker":TICKER,"currency":"EUR","updated_at":datetime.now(timezone.utc).isoformat(),"updated_display":now.strftime("%d/%m/%Y %H:%M"),"data_source":"Yahoo Finance via yfinance; prezzi adjusted","records":records,"backtest":stats,"buy_hold":buyhold,
         "latest":{"date":df.index[-1].strftime("%Y-%m-%d"),"close":round(float(last.Close),4),"score":round(float(last.score),1),"decision":str(last.decision),"rsi14":round(float(last.rsi14),1) if pd.notna(last.rsi14) else None,"roc63":round(float(last.roc63),2) if pd.notna(last.roc63) else None,"roc126":round(float(last.roc126),2) if pd.notna(last.roc126) else None,"trend":int(last.trend_signal),"momentum":int(last.momentum_signal),"kama":int(last.kama_signal),"macd":int(last.macd_signal_flag),"breakout":int(last.breakout_signal),"kamal5":str(last.kamal5_signal)}}
    with open("iwmo_research.json","w",encoding="utf-8") as f: json.dump(out,f,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    print(f"Dati: {len(records)} sedute, ultima {out['latest']['date']} close {out['latest']['close']} score {out['latest']['score']} {out['latest']['decision']}")
if __name__=="__main__": main()
