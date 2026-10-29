-- Teste de sql/features.sql, parte 2: compara features_test.features com o esperado, coluna a coluna.
-- Os casos estão descritos em tests/features_setup.sql. Resultado esperado: falhas = 0 e 2 linhas.
WITH expected (subject_id, hadm_id, age_years, is_male, pao2, fio2, mech_vent, platelet_min, bilirubin_max,
               meanbp_min, dopamine_max, dobutamine_max, epinephrine_max, norepinephrine_max, gcs_min,
               creatinine_max, urineoutput_24h_min, resprate_max, sysbp_min) AS (VALUES
    (1, 101, 70, 1::smallint, 60::float8, 40::float8, 1::smallint, 50::float8, 2.0::float8,
     65::float8, 0::float8, 0::float8, 0::float8, 0.3::float8, 8::float8,
     1.0::float8, 50::float8, 30::float8, 90::float8),
    (2, 102, 40, 0::smallint, 70, NULL, 0::smallint, NULL, NULL,
     NULL, 0, 0, 0, 0, NULL,
     NULL, NULL, NULL, NULL)
),
cmp AS (
    SELECT e.subject_id,
           ARRAY_REMOVE(ARRAY[
               CASE WHEN f.subject_id IS NULL THEN 'linha ausente' END,
               CASE WHEN f.age_years IS DISTINCT FROM e.age_years THEN 'age_years' END,
               CASE WHEN f.is_male IS DISTINCT FROM e.is_male THEN 'is_male' END,
               CASE WHEN f.pao2 IS DISTINCT FROM e.pao2 THEN 'pao2' END,
               CASE WHEN f.fio2 IS DISTINCT FROM e.fio2 THEN 'fio2' END,
               CASE WHEN f.mech_vent IS DISTINCT FROM e.mech_vent THEN 'mech_vent' END,
               CASE WHEN f.platelet_min IS DISTINCT FROM e.platelet_min THEN 'platelet_min' END,
               CASE WHEN f.bilirubin_max IS DISTINCT FROM e.bilirubin_max THEN 'bilirubin_max' END,
               CASE WHEN f.meanbp_min IS DISTINCT FROM e.meanbp_min THEN 'meanbp_min' END,
               CASE WHEN f.dopamine_max IS DISTINCT FROM e.dopamine_max THEN 'dopamine_max' END,
               CASE WHEN f.dobutamine_max IS DISTINCT FROM e.dobutamine_max THEN 'dobutamine_max' END,
               CASE WHEN f.epinephrine_max IS DISTINCT FROM e.epinephrine_max THEN 'epinephrine_max' END,
               CASE WHEN f.norepinephrine_max IS DISTINCT FROM e.norepinephrine_max THEN 'norepinephrine_max' END,
               CASE WHEN f.gcs_min IS DISTINCT FROM e.gcs_min THEN 'gcs_min' END,
               CASE WHEN f.creatinine_max IS DISTINCT FROM e.creatinine_max THEN 'creatinine_max' END,
               CASE WHEN f.urineoutput_24h_min IS DISTINCT FROM e.urineoutput_24h_min THEN 'urineoutput_24h_min' END,
               CASE WHEN f.resprate_max IS DISTINCT FROM e.resprate_max THEN 'resprate_max' END,
               CASE WHEN f.sysbp_min IS DISTINCT FROM e.sysbp_min THEN 'sysbp_min' END
           ], NULL) AS wrong
    FROM expected e
    LEFT JOIN features_test.features f ON f.subject_id = e.subject_id
)
SELECT (SELECT COUNT(*) FROM features_test.features)                          AS linhas,
       COUNT(*) * 18                                                           AS casos,
       SUM(CARDINALITY(wrong))                                                 AS falhas,
       STRING_AGG(subject_id || ': ' || ARRAY_TO_STRING(wrong, ', '), '; ')
           FILTER (WHERE CARDINALITY(wrong) > 0)                               AS quais
FROM cmp
