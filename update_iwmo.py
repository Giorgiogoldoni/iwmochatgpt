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

def t3(series, period=5, volume_factor=0.7):
    e1=ema(series,period); e2=ema(e1,period); e3=ema(e2,period)
    e4=ema(e3,period); e5=ema(e4,period); e6=ema(e5,period)
    v=volume_factor
    c1=-(v**3); c2=3*v*v+3*v**3
    c3=-6*v*v-3*v-3*v**3; c4=1+3*v+3*v*v+v**3
    return c1*e6+c2*e5+c3*e4+c4*e3

def heikin_ashi_t3(data, period=5, volume_factor=0.7):
    ha_close=(data["Open"]+data["High"]+data["Low"]+data["Close"])/4
    ha_open=pd.Series(index=data.index,dtype=float)
    ha_open.iloc[0]=(data["Open"].iloc[0]+data["Close"].iloc[0])/2
    for i in range(1,len(data)):
        ha_open.iloc[i]=(ha_open.iloc[i-1]+ha_close.iloc[i-1])/2
    ha_high=pd.concat([data["High"],ha_open,ha_close],axis=1).max(axis=1)
    ha_low=pd.concat([data["Low"],ha_open,ha_close],axis=1).min(axis=1)
    return {k:t3(v,period,volume_factor) for k,v in
            {"open":ha_open,"high":ha_high,"low":ha_low,"close":ha_close}.items()}

def rsi(close,n=14):
    d=close.diff(); gain=d.clip(lower=0); loss=-d.clip(upper=0)
    ag=gain.ewm(alpha=1/n,min_periods=n,adjust=False).mean()
    al=loss.ewm(alpha=1/n,min_periods=n,adjust=False).mean()
    rs=ag/al.replace(0,np.nan)
    return 100-100/(1+rs)

def calc_stats(ret, position, cost_bps=0):
    held=position.shift(1).fillna(0)
    turnover=position.diff().abs().fillna(position.iloc[0] if len(position) else 0).shift(1).fillna(0)
    strat=ret.fillna(0)*held-turnover*(cost_bps/10000)
    eq=(1+strat).cumprod()
    years=max(len(strat)/252,0.1)
    cagr=(eq.iloc[-1]**(1/years)-1)*100 if eq.iloc[-1]>0 else -100
    dd=(eq/eq.cummax()-1).min()*100
    vol=strat.std()*np.sqrt(252)
    sharpe=(strat.mean()*252/vol) if vol and np.isfinite(vol) else 0
    entries=int(((position.diff().fillna(position.iloc[0] if len(position) else 0)>0)).sum())
    exits=int(((position.diff().fillna(0)<0)).sum())
    return {"cagr_pct":round(cagr,2),"max_drawdown_pct":round(float(dd),2),"sharpe":round(float(sharpe),2),"exposure_pct":round(float(position.mean()*100),1),
            "entries":entries,"exits":exits,"round_trip_trades":min(entries,exits),"cost_bps_per_trade":cost_bps}


# Predictive layer: historical analogues, with strict as-of-date training.
# Predictive engine version: analogue model v1.4
PRED_FEATURES = ["ret5","ret20","ret63","ret126","vol20","rsi14","kama_gap","ma_gap","donchian_pos"]

def predictive_features(df):
    c=df["Close"]
    f=pd.DataFrame(index=df.index)
    f["ret5"]=c.pct_change(5)
    f["ret20"]=c.pct_change(20)
    f["ret63"]=c.pct_change(63)
    f["ret126"]=c.pct_change(126)
    f["vol20"]=c.pct_change().rolling(20).std()*np.sqrt(252)
    f["rsi14"]=df["rsi14"]/100.0
    f["kama_gap"]=df["kama_fast"]/c-1
    f["ma_gap"]=df["ma38"]/df["ma200"]-1
    width=(df["donchian_high"]-df["donchian_low"]).replace(0,np.nan)
    f["donchian_pos"]=(c-df["donchian_low"])/width
    return f.replace([np.inf,-np.inf],np.nan)

def analogue_forecast(X, target, asof, horizon, lookback=1260, neighbours=60):
    # A training label is eligible only when its full forward horizon ended before asof.
    end=asof-horizon
    start=max(0,end-lookback)
    ids=np.arange(start,end)
    if len(ids)==0: return None
    good=np.isfinite(X[ids]).all(axis=1)&np.isfinite(target[ids])
    ids=ids[good]
    if len(ids)<80 or not np.isfinite(X[asof]).all(): return None
    train=X[ids]
    mu=train.mean(axis=0); sd=train.std(axis=0)
    sd=np.where(sd<1e-8,1.0,sd)
    z=(train-mu)/sd
    q=(X[asof]-mu)/sd
    dist=np.sqrt(np.mean((z-q)**2,axis=1))
    take=np.argsort(dist)[:min(neighbours,len(ids))]
    chosen=ids[take]; d=dist[take]
    weights=1.0/(d+0.15)
    vals=target[chosen]
    pred=float(np.average(vals,weights=weights))
    prob=float(np.average((vals>0).astype(float),weights=weights))
    return {"expected_return_pct":round(pred*100,2),"prob_positive_pct":round(prob*100,1),
            "analogues":int(len(take)),"mean_analogue_distance":round(float(np.mean(d)),3),
            "historical_mean_pct":round(float(np.mean(vals)*100),2)}

def predictive_layer(df):
    Xdf=predictive_features(df)
    X=Xdf.to_numpy(dtype=float)
    c=df["Close"].to_numpy(dtype=float)
    horizons=[5,10,20]
    targets={h:np.r_[c[h:]/c[:-h]-1,np.full(h,np.nan)] for h in horizons}
    latest={}
    for h in horizons:
        latest[str(h)]=analogue_forecast(X,targets[h],len(df)-1,h)
    # Weekly walk-forward evaluation. Every forecast is trained only on labels
    # whose complete forward horizon was already observable on that date.
    validation={}
    first=max(756, int(len(df)*0.45))
    for h in horizons:
        obs=[]
        for i in range(first,len(df)-h,5):
            p=analogue_forecast(X,targets[h],i,h)
            if p is None: continue
            actual=float(targets[h][i])
            row=df.iloc[i]
            momentum_call=bool(row["roc63"]>0 and row["roc126"]>0)
            trend_call=bool(row["Close"]>row["ma200"] and row["ma38"]>row["ma200"])
            obs.append((p,actual,momentum_call,trend_call))
        if obs:
            probs=np.array([a[0]["prob_positive_pct"]/100 for a in obs])
            actuals=np.array([a[1] for a in obs])
            predicted=np.array([a[0]["expected_return_pct"]/100 for a in obs])
            positive=(actuals>0)
            direction=float(np.mean((probs>=0.5)==positive)*100)
            base=float(np.mean(positive)*100)
            mom_acc=float(np.mean(np.array([a[2] for a in obs])==positive)*100)
            trend_acc=float(np.mean(np.array([a[3] for a in obs])==positive)*100)
            validation[str(h)]={"observations":len(obs),
                "direction_accuracy_pct":round(direction,1),
                "always_positive_baseline_pct":round(base,1),
                "momentum_baseline_accuracy_pct":round(mom_acc,1),
                "trend_baseline_accuracy_pct":round(trend_acc,1),
                "beats_always_positive_baseline":bool(direction>base),
                "brier_score":round(float(np.mean((probs-positive.astype(float))**2)),4),
                "base_rate_brier_score":round((base/100)*(1-base/100),4),
                "forecast_actual_corr":round(float(np.corrcoef(predicted,actuals)[0,1]),3) if len(obs)>2 and np.std(predicted)>0 and np.std(actuals)>0 else None,
                "mean_realized_pct":round(float(np.mean(actuals)*100),2),
                "mean_realized_when_prob_ge_55_pct":round(float(np.mean(actuals[probs>=.55])*100),2) if np.any(probs>=.55) else None,
                "positive_rate_pct":round(base,1)}
        else:
            validation[str(h)]={"observations":0}
    beats=sum(1 for z in validation.values() if z.get("beats_always_positive_baseline"))
    status="VALIDAZIONE_INIZIALE_POSITIVA" if beats>=2 else "NON_VALIDATO"
    return {"status":status,"method":"K-nearest historical analogues; features standardized on eligible past sample; inverse-distance weighting",
            "horizons_sessions":horizons,"validation_sampling":"weekly; expanding/rolling as-of-date; 1260-session maximum training window",
            "latest":{"as_of":df.index[-1].strftime("%Y-%m-%d"),"horizons":latest},
            "validation":validation}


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
    # Stand-alone Heikin Ashi T3: T3(5, 0.7) applied separately to HA OHLC.
    # Bullish T3 candle (HA-T3 close > HA-T3 open) = long; bearish = flat.
    # Signal at close, position applied from following session; no other filters.
    ha_t3=heikin_ashi_t3(df,5,0.7)
    for key,value in ha_t3.items(): df["ha_t3_"+key]=value
    ha_t3_valid=df[["ha_t3_open","ha_t3_close"]].notna().all(axis=1)
    ha_t3_position=(df["ha_t3_close"]>df["ha_t3_open"]).astype(float).where(ha_t3_valid,0.0)
    ret=c.pct_change()
    # Stand-alone Donchian-style breakout systems: no trend/KAMA/score filters.
    # A close breakout is acted on from the next session; state persists until
    # the opposite breakout. Compare 5/10/20 sessions without parameter fitting.
    def breakout_position(window):
        buy=c>h.shift(1).rolling(window).max()
        sell=c<l.shift(1).rolling(window).min()
        events=np.where(buy,1,np.where(sell,-1,0))
        state=0; values=[]
        for event in events:
            if event==1: state=1
            elif event==-1: state=0
            values.append(float(state))
        return pd.Series(values,index=df.index),buy,sell

    k5_position,k5_buy,k5_sell=breakout_position(5)
    k10_position,k10_buy,k10_sell=breakout_position(10)
    k20_position,k20_buy,k20_sell=breakout_position(20)
    df["kamal5_buy"]=k5_buy; df["kamal5_sell"]=k5_sell
    df["kamal5_signal"]=np.where(k5_buy,"BUY",np.where(k5_sell,"SELL",""))
    positions={
      "Trend MA38/200":df.trend_signal.astype(float),
      "Momentum ROC63/126":df.momentum_signal.astype(float),
      "KAMA Fast/Slow":df.kama_signal.astype(float),
      "KAMAL5 breakout 5":k5_position,
      "Breakout 10":k10_position,
      "Donchian breakout 20":k20_position,
      "Composite score >=60":(df.score>=60).astype(float)
    }
    stats={name:calc_stats(ret,pos) for name,pos in positions.items()}
    ha_t3_gross=calc_stats(ret,ha_t3_position)
    ha_t3_costs={str(bps):calc_stats(ret,ha_t3_position,cost_bps=bps) for bps in [0,5,10,20]}
    stats["Heikin Ashi T3 (standalone)"]=ha_t3_gross
    stats["Heikin Ashi T3 (net 5 bps)"]=ha_t3_costs["5"]
    ha_split=int(len(df)*0.70)
    ha_t3_robustness={
      "split_date":df.index[ha_split].strftime("%Y-%m-%d"),
      "first_70pct":calc_stats(ret.iloc[:ha_split],ha_t3_position.iloc[:ha_split],cost_bps=5),
      "last_30pct":calc_stats(ret.iloc[ha_split:],ha_t3_position.iloc[ha_split:],cost_bps=5),
      "cost_sensitivity_0_5_10_20_bps_per_execution":ha_t3_costs,
      "rule":"Long when Heikin Ashi T3 candle is bullish (T3 close > T3 open); flat when bearish. T3 period=5, volume factor=0.7. No filters.",
      "execution":"Signal at close; position and transaction cost applied from next session."
    }
    # Friction sensitivity, charged per entry and exit execution.
    cost_sensitivity={str(bps):calc_stats(ret,k5_position,cost_bps=bps) for bps in [0,5,10,20]}
    stats["KAMAL5 breakout 5"]["net_5bps"] = cost_sensitivity["5"]
    # Fixed-rule chronological robustness split; no parameter optimization.
    split=int(len(df)*0.70)
    k5_daily=ret.fillna(0)*k5_position.shift(1).fillna(0)
    robustness={
      "split_date":df.index[split].strftime("%Y-%m-%d"),
      "first_70pct":calc_stats(ret.iloc[:split],k5_position.iloc[:split],cost_bps=5),
      "last_30pct":calc_stats(ret.iloc[split:],k5_position.iloc[split:],cost_bps=5),
      "cost_sensitivity_5bps_per_execution":cost_sensitivity,
      "comparison_note":"Fixed 5/10/20-session breakout rules; no parameter fitting. Signal at close, execution next session."
    }
    buyhold=calc_stats(ret,pd.Series(1.0,index=df.index))
    last=df.iloc[-1]
    prediction=predictive_layer(df)
    cols=["Open","High","Low","Close","Volume","ma38","ma200","kama10","kama_fast","kama_slow","roc63","roc126","rsi14","macd","macd_signal","donchian_high","donchian_low","score","decision"]
    records=[]
    for ix,row in df.iterrows():
        item={"date":ix.strftime("%Y-%m-%d")}
        for col in cols:
            val=row[col]
            if col=="decision":
                item[col.lower()]=str(val)
            elif pd.isna(val) or not np.isfinite(float(val)):
                item[col.lower()]=None
            else:
                item[col.lower()]=int(val) if col=="Volume" else round(float(val),4)
        item["trend_signal"]=int(row.trend_signal); item["momentum_signal"]=int(row.momentum_signal)
        item["kama_signal"]=int(row.kama_signal); item["macd_signal_flag"]=int(row.macd_signal_flag)
        item["breakout_signal"]=int(row.breakout_signal); item["kamal5_signal"]=str(row.kamal5_signal)
        records.append(item)
    now=datetime.now(ZoneInfo("Europe/Rome"))
    out={"ticker":TICKER,"currency":"EUR","updated_at":datetime.now(timezone.utc).isoformat(),"updated_display":now.strftime("%d/%m/%Y %H:%M"),"data_source":"Yahoo Finance via yfinance; prezzi adjusted","records":records,"backtest":stats,"buy_hold":buyhold,"prediction":prediction,
         "kamal5":{"rule":"BUY when close > previous 5-session high; SELL/exit when close < previous 5-session low; otherwise hold position. No additional filters.","position":int(k5_position.iloc[-1]),"backtest_gross":stats["KAMAL5 breakout 5"],"backtest_net_5bps":stats["KAMAL5 breakout 5"]["net_5bps"],"standalone_robustness":robustness,"variants":{"5":stats["KAMAL5 breakout 5"],"10":stats["Breakout 10"],"20":stats["Donchian breakout 20"]}},
         "heikin_ashi_t3":{"rule":"Long when Heikin Ashi T3 candle is bullish (T3 close > T3 open); flat when bearish. T3 period=5, volume factor=0.7. No filters.","position":int(ha_t3_position.iloc[-1]),"current_candle":"BULLISH" if ha_t3_position.iloc[-1] else "BEARISH","backtest_gross":ha_t3_gross,"backtest_net_5bps":ha_t3_costs["5"],"standalone_robustness":ha_t3_robustness,"cost_sensitivity":ha_t3_costs},
         "latest":{"date":df.index[-1].strftime("%Y-%m-%d"),"close":round(float(last.Close),4),"score":round(float(last.score),1),"decision":str(last.decision),"rsi14":round(float(last.rsi14),1) if pd.notna(last.rsi14) else None,"roc63":round(float(last.roc63),2) if pd.notna(last.roc63) else None,"roc126":round(float(last.roc126),2) if pd.notna(last.roc126) else None,"trend":int(last.trend_signal),"momentum":int(last.momentum_signal),"kama":int(last.kama_signal),"macd":int(last.macd_signal_flag),"breakout":int(last.breakout_signal),"kamal5":str(last.kamal5_signal)}}
    with open("iwmo_research.json","w",encoding="utf-8") as f: json.dump(out,f,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    print(f"Dati: {len(records)} sedute, ultima {out['latest']['date']} close {out['latest']['close']} score {out['latest']['score']} {out['latest']['decision']}")
if __name__=="__main__": main()
