# Changement de spécification daté : 1.12.2026, 17 h 40

Copie publique de la note de l'auteur, placée à côté de `docs/analysis_plan.md`.

`docs/analysis_plan.md` est gelé (commit 3cbc41f, 1.12.2026, 17 h 19). Ces trois décisions de Dylan (réponses aux questions Q9, Q10 et Q11 posées le 1.12.2026) le complètent. Elles ont été prises après le premier run HAR du 1.12 (17 h 34), mais aucune ne dépend de ses résultats : elles portent sur des points que le plan ne tranchait pas, ou que deux sources tranchaient différemment.

## Q9 : test des révisions SEP
- Test principal des révisions, tel qu'annoncé à la superviseure dans l'e-mail du 13.11 (« I test this only in HAR, with one coefficient common to all stocks ») : HAR poolé (une constante par action) + calendrier + `sep_rev`, comparé au HAR poolé + calendrier. Exploratoire, hors des familles Holm de T1 à T4.
- Analyse complémentaire prévue par le plan (B3, « HAR* + calendar + sep_rev, one coefficient common to all stocks ») : HAR* par action + calendrier par action + un coefficient `sep_rev` commun, estimé conjointement par Frisch-Waugh. Pour chaque action, on régresse la cible et `sep_rev` sur les régresseurs de l'action (HAR et calendrier, avec constante) ; on estime le coefficient commun sur les résidus empilés ; les coefficients de chaque action s'en déduisent.
- Justification : le plan dit « HAR* » et la consigne de phase C disait « seulement dans le HAR poolé » ; HAR* est le HAR par action, donc les deux lectures diffèrent. L'e-mail du 13.11 à la superviseure fixe le test principal, et le plan est conservé comme analyse complémentaire (règle de conflit des notes de projet : la communication écrite la plus récente fixe le résultat principal ; un élément du plan qui va au-delà est conservé comme analyse complémentaire).

## Q10 : échantillon de la comparaison des révisions
- Les deux modèles de la comparaison (avec et sans `sep_rev`) sont estimés sur le même échantillon : origines à partir du 2008-02-20, purgées (fin de la cible au plus tard le 31 décembre précédent), jusqu'au 31 décembre qui précède l'année de test, sans réserve de validation, comme le prévoit le protocole des révisions (« Entraînement initial : 20 février 2008 au 31 décembre 2015, soit 33 publications » ; « Validation : aucune sélection sur les révisions »). Test du 2016-01-01 au 2026-11-02, réestimation chaque janvier, colonne `as_of_year` de l'année de test.
- Phrase prévue pour l'article : « aucune sélection de modèle, donc pas d'échantillon de validation pour ce test » (décision de Dylan, 1.12.2026 : la comparaison des révisions n'a pas de réserve de validation).
- Cette référence (HAR poolé + calendrier estimé dès 2008) n'est pas celle des tests du calendrier T3 et T4 (estimés dès 2002 sur la période des poids du LSTM) : à préciser dans l'article.

## Q11 : erreurs standard des coefficients du HAR poolé
- Erreurs standard de Driscoll-Kraay, avec le nombre de retards fixé par la même règle que Newey-West : L = max(h − 1, ⌊4 (T/100)^(2/9)⌋), T = nombre de dates de l'échantillon d'estimation.
- erreurs MCO calculées au premier run ; remplacées par Driscoll-Kraay, car les MCO ignorent une dépendance connue d'avance (actions corrélées, cibles qui se chevauchent) ; ce changement ne touche ni les prévisions ni les tests DM.
- Les erreurs MCO restent en annexe : `tables/har_pooled_coefficients_ols.csv`.
