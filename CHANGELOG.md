# Changelog — volatility-forecasting

Rejestr błędów i poprawek. Bug and fix log.

## v1.0.0 — pierwsze wydanie / initial release

Naprawione / Fixed:

1. **Prognozy oceniane z podglądem przyszłości** — model dopasowany na całym
   szeregu wygląda świetnie i nic nie znaczy. Prognozy powstają wyłącznie
   z informacji dostępnej przed danym dniem, w oknie kroczącym
   (`backtest.py`).
   *Forecasts scored on an in-sample fit look excellent and mean nothing;
   they are now produced one day ahead from prior information only.*

2. **Porównanie modeli bez testu istotności** — sama różnica w stracie nie mówi,
   czy model jest lepszy, czy miał szczęście. Dodano test Diebolda-Mariano
   (`evaluate.py: diebold_mariano`).
   *A raw loss difference cannot tell skill from luck; added the
   Diebold-Mariano test.*

3. **Ocena na niespójnej podstawie** — prognoza dotyczy zmienności zamknięcie do
   zamknięcia, więc przybliżeniem musi być kwadrat zwrotu, a nie estymator
   śróddzienny. Straty liczone są na tej samej podstawie (`evaluate.py`).
   *The forecast targets close-to-close volatility, so the proxy must be the
   squared return rather than an intraday estimator; losses now use one basis.*

4. **Sam wskaźnik przekroczeń nie wystarcza do oceny VaR** — dochodzi pytanie,
   czy przekroczenia nie skupiają się w seriach. Obok testu Kupca liczony jest
   test Christoffersena na pokrycie warunkowe (`var.py`).
   *An exception rate alone cannot show whether breaches cluster; the
   Christoffersen conditional-coverage test runs alongside Kupiec.*
