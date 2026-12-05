# Note datée : 2.12.2026, 23 h 30 (relecture de l'évaluation LSTM de 23 h 03)

Copie publique de la note de l'auteur. Le texte gelé de `docs/analysis_plan.md` n'est pas modifié ; une ligne de renvoi est ajoutée.

## Paire retirée : « LSTM + calendrier contre HAR* + calendrier »
- Chronologie : cette paire ne figure ni dans la liste B5 du plan ni dans une note datée. elle a été ajoutée sans décision de l'auteur dans `src/lstm_eval.py` le 2.12.2026 vers 11 h 15, avant tout résultat de test LSTM ; elle a été calculée une fois avec l'évaluation de 16 h 50 et rapportée dans `tables/dm_lstm_fed.csv`.
- Décision : retirée, parce qu'elle n'était pas pré-spécifiée et que ses résultats ont été vus. Elle n'apparaît plus dans les tables ; la version qui la contenait est conservée dans `tables/archive/2026-12-02/dm_lstm_fed_before_withdrawal.csv`, pour la trace. Si l'auteur veut la réintroduire, ce sera comme analyse additionnelle, ajoutée après les résultats et signalée comme telle.

## B6 pour T1 et T2
- La sensibilité « DM sans les jours plancher » (B6, décision Q2a du 1.12) est maintenant produite pour T1 à T4 dans `tables/dm_t1_t4_without_floored.csv`, hors Holm. Elle manquait pour T1 et T2.

## Q17 : formulation
- Décision Q17a : « si `sep_next_h` est toujours nul à l'entraînement, impose zéro en validation et au test ». Le code maintient un canal constant à sa valeur d'entraînement : pour le seul cas réel (`sep_next_1` et `sep_next_5`, spécification calendrier, année de test 2008), c'est exactement « impose zéro ». Le cas d'un canal constant à 1 n'arrive pas dans les données ; il est couvert par un test (canal maintenu à 1).

## Provenance des prévisions LSTM
- Les 384 prévisions (24 de réglage, 360 de grille) ont été produites par le code d'empreinte `5fe591205574a651` (modules d'entraînement de `code/src/` à 11 h 13). Une copie exacte de ces modules est dans `outputs/forecasts/_code_at_run/`.
- Les corrections de 23 h 30 touchent le lanceur (`run_parallel.py` : attente d'une tâche verrouillée, panel de réglage écrit de façon atomique ; `launch_lstm.py` : essai réduit hors des dossiers de production). Elles ne changent aucune prévision, mais elles changent l'empreinte du code : une relance avec le code actuel réentraînerait toutes les tâches au lieu de les reprendre.
