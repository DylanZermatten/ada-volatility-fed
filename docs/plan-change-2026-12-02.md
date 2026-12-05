# Changement de spécification daté : 2.12.2026, 8 h 31

Copie publique de la note de l'auteur, placée à côté de `docs/analysis_plan.md`.

`docs/analysis_plan.md` est gelé (commit 3cbc41f, 1.12.2026, 17 h 19). Ces décisions de l'auteur (2.12.2026, 8 h 31 ; réponses aux questions Q12 et Q13 posées le 1.12.2026) précisent le réglage du LSTM et la façon dont les variables Fed y entrent ; le plan (point 6, réglage ; LSTM avec variables Fed, exploratoire) ne les fixait pas. Elles sont prises avant tout calcul de perte de test du LSTM : la grille de base lancée le 1.12 au soir (configuration A, provisoire) n'a servi à aucune perte de test.

## Q12 : critère du réglage
- Le réglage (au plus 6 configurations, une variable à la fois, dans l'ordre : unités, puis taux d'apprentissage, puis dropout, sur la première fenêtre) retient la configuration qui minimise la QLIKE de validation 2007, en moyenne sur les 3 seeds.
- La QLIKE de validation passe de la log-variance à la variance exactement comme au test : σ̂² = c·exp(ŷ), c calculé sur l'entraînement avec la même fonction que pour HAR.
- L'entraînement reste en MSE sur la log-variance.
- La configuration retenue est réutilisée telle quelle, sans nouveau réglage, pour le LSTM + calendrier et le LSTM + calendrier + `sep_rev`.

## Q13 : entrée des variables Fed dans le LSTM
- Les variables Fed entrent comme canaux d'entrée supplémentaires à chaque pas de la fenêtre de 22 jours ; chaque valeur est celle connue à sa propre date.
- La standardisation des entrées continues (`sep_rev`) est calculée sur l'échantillon d'entraînement seulement ; les indicatrices 0/1 (`fomc_next_h`, `sep_next_h`) restent telles quelles.

## Q15 et Q14 — Décisions de l'auteur, 2.12.2026, 8 h 49
- Q15a : une configuration par horizon, comme le veut la règle de réglage : h = 1, 32 unités, lr 0,001, dropout 0 (configuration A) ; h = 5, 16 unités, lr 0,001, dropout 0.
- Phrase pour l'article : à h = 5, l'écart de QLIKE de validation entre les configurations (3,7e-7 entre A et 16 unités) est bien plus petit que l'écart entre seeds (environ 3e-4), donc le réglage n'y est pas informatif.
- Q14a : le LSTM + calendrier + `sep_rev` et son comparateur LSTM + calendrier (test 2016–2026) sont entraînés sur les origines à partir du 2008-02-20, avec la même validation (252 dernières dates) pour l'arrêt anticipé.
