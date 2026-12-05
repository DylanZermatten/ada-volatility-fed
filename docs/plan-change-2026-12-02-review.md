# Changement de spécification daté : 2.12.2026, 10 h 49 (décisions Q16 à Q20 après la relecture du code LSTM)

Décisions de l'auteur, rédigées le 2.12.2026 à 10 h 55, avant tout nouveau résultat. Copie publique de la note de l'auteur. Le texte gelé de `docs/analysis_plan.md` (commit 3cbc41f) n'est pas modifié ; seule une ligne de renvoi est ajoutée sous « Dated changes after the freeze ».

## Ce qui existait déjà au moment de ces décisions
- Un premier réglage du LSTM sur la validation 2007 (ancien protocole : arrêt anticipé sur la MSE en log-variance brute, échelle Q12b) : 32 unités pour h = 1, 16 unités pour h = 5 (`outputs/logs/lstm_tuning.csv`, conservé dans l'espace provisoire).
- 300 fichiers de prévisions LSTM provisoires (grilles base u32 h = 1 et h = 5, base u16 h = 5, calendrier u32 h = 1 et u16 h = 5, réglage), dont aucune perte de test n'a été calculée.
- Tous les résultats HAR du 1.12 (validation 2007, pertes, DM T3/T4, coefficients poolés, analyse des révisions), produits avec l'ancien calendrier de mars 2020.

## Choix révisés et raisons
- Q16a, moyenne des seeds : la prévision finale de chaque clé (spécification, horizon, année, action, date) est la moyenne des trois f_s = c_s·exp(ŷ_s), seeds 42, 43 et 44 exigées, c_s estimé sur les résidus log des seules lignes d'entraînement de la seed. Raison : le plan prévoit une moyenne de 3 seeds sans dire laquelle ; la moyenne en variance garde la correction de biais propre à chaque seed. Le réglage (Q12) garde la moyenne des trois QLIKE individuelles de validation.
- Q17a, canal Fed constant : un canal Fed constant dans les fenêtres d'entraînement (cas de `sep_next_h` toujours nul en 2008) est mis à cette valeur à tous les pas en validation et au test du pli, et journalisé. Raison : ses poids d'entrée ne reçoivent aucun gradient et restent aléatoires ; ils n'agiraient qu'au test.
- Q18a, échelle de `sep_rev` dans le LSTM : pour chaque pli et chaque horizon, les quatre écarts-types des révisions brutes utilisent les publications disponibles au plus tard à la clôture de la dernière origine des poids (2016, h = 5 : 16.12.2014 inclus, SEP du 17.12.2014 exclue), figés pour la validation et le test ; centrage de `sep_rev` sur l'entraînement. Raison : l'ancienne échelle incluait les SEP de l'année de validation. Le HAR des révisions garde sa convention annuelle documentée (aucune validation).
- Q19a, perte et arrêt anticipé : poids et meilleure époque choisis avec la même MSE sur les cibles log standardisées par action (`train_mse_z`, `val_mse_z`), 10 époques au plus, patience 2. Raison : l'entraînement pondérait chaque action par 1/s², pas l'arrêt anticipé. Le réglage 2007 est refait selon Q12 ; ses gagnants par horizon servent aux quatre spécifications ; 32 et 16 unités étaient les gagnants de l'ancien protocole.
- Q20a, mars 2020 : `fomc_next_h` et `sep_next_h` suivent l'information publique à chaque clôture, pour HAR et LSTM. La réunion prévue les 17-18 mars 2020 compte jusqu'à la clôture du vendredi 13 mars ; dès la clôture du 16 mars elle ne compte plus (annonce du dimanche 15 mars : conférence de presse de Powell, transcription p. 5 et 14). La réunion d'urgence du 15 mars reste hors des réunions programmées ; aucune révision SEP n'est créée en mars 2020. Cette décision remplace Q1b et Q8b pour les clôtures postérieures à l'annonce. Raison : l'indicateur doit être connu à la clôture de t.

## Sorties provisoires remplacées et conservées à part
- Les 300 fichiers LSTM provisoires et les journaux de l'ancien protocole sont déplacés dans `outputs/provisional-2026-12-02/`.
- Les prévisions HAR et les tables et figures HAR du 1.12 sont copiées dans `outputs/provisional-2026-12-02/` et `tables/archive/2026-12-01/`, puis régénérées avec le calendrier corrigé.
- Les nouvelles prévisions vont dans `outputs/forecasts/`, vide au départ.
