# IWMO CHATGPT — Research Lab

Repository indipendente per analisi tecnica e modelli di segnalazione su iShares Edge MSCI World Momentum Factor UCITS ETF (IWMO).

## Componenti
- `index.html`: dashboard interattiva con candele OHLC, Heikin Ashi T3, Donchian 20, KAMA, medie mobili, RSI e segnali.
- `update_iwmo.py`: download Yahoo Finance e calcolo indicatori / modelli.
- `iwmo_research.json`: dati OHLC, indicatori, segnali, score e metriche di backtest.
- `.github/workflows/update.yml`: aggiornamento automatico alle 11:00 e 23:00 Europe/Rome (schedule GitHub best-effort; workflow_dispatch disponibile).

## Modelli iniziali
1. Trend MA38/MA200.
2. Momentum ROC63/ROC126.
3. KAMA fast/slow.
4. MACD 12/26/9.
5. Breakout Donchian 20.
6. Score composito (pesi: trend 30%, momentum 25%, KAMA 20%, MACD 15%, RSI sopra 50 10%).

Soglie score: BUY >=75; ACCUMULA >=60; MANTIENI >=45; RIDUCI >=30; VENDI <30.

## Backtest
Long-only, segnali calcolati alla chiusura e applicati dal giorno successivo. Metriche lorde: nessun costo, spread, slippage o impatto fiscale. I risultati storici non garantiscono risultati futuri. Prima di considerare operativo un modello occorrono validazione walk-forward, confronto con buy-and-hold e controllo del rischio di overfitting.

## Dati
Yahoo Finance, ticker `IWMO.MI`, prezzi adjusted. Il file storico iniziale è un seed copiato dal progetto di monitoraggio esistente; il workflow autonomo sovrascrive i dati con il nuovo download.

## GitHub Pages
Attivare Pages da Settings → Pages → Deploy from a branch → `main` / `root`. Dashboard: `https://giorgiogoldoni.github.io/iwmochatgpt/`.
