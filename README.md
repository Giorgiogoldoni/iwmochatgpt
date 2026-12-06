# IWMO CHATGPT — Research Lab

Repository indipendente per analisi tecnica e modelli di segnalazione su iShares Edge MSCI World Momentum Factor UCITS ETF (IWMO).

## Componenti
- `index.html`: dashboard interattiva con candele OHLC, Heikin Ashi T3, Donchian 20, KAMA, medie mobili, RSI e segnali.
- `update_iwmo.py`: download Yahoo Finance, indicatori e modello predittivo basato su analogie storiche.
- `iwmo_research.json`: dati OHLC, indicatori, segnali, score e metriche di backtest.
- `.github/workflows/update.yml`: aggiornamento automatico alle 11:00 e 23:00 Europe/Rome (schedule GitHub best-effort; workflow_dispatch disponibile).

## Modelli iniziali
1. Trend MA38/MA200.
2. Momentum ROC63/ROC126.
3. KAMA fast/slow.
4. MACD 12/26/9.
5. Breakout Donchian 20.
6. **KAMAL5 breakout stateful**: entra quando la chiusura supera il massimo delle 5 sedute precedenti; esce quando scende sotto il minimo delle 5 sedute precedenti; mantiene la posizione tra i due eventi. Segnali alla chiusura, esecuzione dalla seduta successiva. Backtest autonomo senza filtri, esecuzione dalla seduta successiva, confronto non ottimizzato con breakout 10/20 sedute e sensibilità costi 0/5/10/20 bps per eseguito; include split cronologico 70/30.
7. Score composito (pesi: trend 30%, momentum 25%, KAMA 20%, MACD 15%, RSI sopra 50 10%).
8. **Modello predittivo KNN analogico**: stima rendimento atteso e probabilità positiva a 5, 10 e 20 sedute usando analogie storiche vicine, con pesi inversi alla distanza. Le variabili includono momentum su più finestre, volatilità, RSI, distanza dalla KAMA, struttura MA38/MA200 e posizione nel canale Donchian.

## Validazione del modello predittivo
- Walk-forward settimanale: ogni previsione usa soltanto etichette storiche il cui intero orizzonte futuro era già concluso alla data di previsione.
- Finestra di addestramento massima: 1.260 sedute; 60 analogie più vicine; minimo 80 osservazioni storiche eleggibili.
- Orizzonti separati: 5, 10 e 20 sedute.
- Metriche pubblicate: accuratezza direzionale, Brier score, correlazione tra rendimento previsto e realizzato, rendimento medio realizzato e tasso storico di sedute positive.
- Le previsioni non sono considerate operative finché non mostrano stabilità fuori campione, confronto con il semplice tasso storico positivo e robustezza a costi e regimi differenti. Il KNN è un primo benchmark predittivo, non una promessa di capacità anticipatoria.

Soglie score: BUY >=75; ACCUMULA >=60; MANTIENI >=45; RIDUCI >=30; VENDI <30.

## Backtest
Long-only, segnali calcolati alla chiusura e applicati dal giorno successivo. Metriche lorde: nessun costo, spread, slippage o impatto fiscale. I risultati storici non garantiscono risultati futuri. Prima di considerare operativo un modello occorrono validazione walk-forward, confronto con buy-and-hold e controllo del rischio di overfitting.

## Dati
Yahoo Finance, ticker `IWMO.MI`, prezzi adjusted. Il file storico iniziale è un seed copiato dal progetto di monitoraggio esistente; il workflow autonomo sovrascrive i dati con il nuovo download.

## GitHub Pages
Attivare Pages da Settings → Pages → Deploy from a branch → `main` / `root`. Dashboard: `https://giorgiogoldoni.github.io/iwmochatgpt/`.
