# vuaa-ai-predictor

## Opravená verzia

Notebook [`vuaa_predikcia_opravena.ipynb`](vuaa_predikcia_opravena.ipynb) opravuje metodiku pôvodného prototypu a vyhodnocuje predikciu VUAA v EUR mimo vzorky.

- Stacionárne vstupy namiesto surových cenových úrovní (percentuálne zmeny, pomery, realizovaná volatilita, kĺzavé z-skóre).
- Walk-forward krížová validácia s purge medzerou rovnou horizontu.
- Porovnanie s baseline „vždy rast“: ROC AUC, Brier skóre a kalibrácia.
- Podmienené EUR cenové scenáre kvantilovou regresiou na `^SP500TR/EURUSD`.
- Denník predpovedí sa pripisuje (append) a cieľové dátumy sú obchodné dni.

**Verdikt mimo vzorky:** smerová predikcia nemá reálnu výhodu (AUC ~0,47–0,51, pod baseline „vždy rast“). Cenové pásma 15–85 % sú dobre kalibrované (pokrytie 68,6–71,2 %).
