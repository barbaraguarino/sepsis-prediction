-- Rótulo, passos 3 (subida do SOFA) e 4 (atribuição) da §10 do Planejamento, e critério 5 da coorte (§11).
-- Depende de sepsis.cohort (sql/cohort.sql), sepsis.suspected_infection (sql/suspected_infection.sql) e
-- sepsis.sofa_hourly (sql/sofa_score.sql).
--
-- Saídas:
--   sepsis.episode_rise: uma linha por episódio de infecção suspeita, com as duas marcações de subida.
--   sepsis.cohort_final: a coorte depois do critério 5, uma linha por paciente, com o rótulo y e o início da HOS.

-- Subida de pelo menos 2 pontos numa sequência de SOFA horário, em ordem de hora.
-- Cada hora é comparada com o menor SOFA das horas anteriores da mesma janela (decisão da autora em
-- 29/10/2026, abordagem A): a "hora posterior" pode ser qualquer hora depois de uma hora com SOFA mais baixo.
-- A primeira hora da janela não tem com o que ser comparada; o valor dela já é medida da janela e, se for alto,
-- conta como disfunção preexistente (§10, passo 3).
-- min_hr: a hora com a subida precisa ter hr >= min_hr (nulo = sem exigência, como no critério 5).
CREATE OR REPLACE FUNCTION sepsis.sofa_rise(sofa smallint[], hr int[], min_hr int)
RETURNS boolean LANGUAGE sql IMMUTABLE AS $$
    SELECT COALESCE(BOOL_OR(s - prev_min >= 2 AND (min_hr IS NULL OR h >= min_hr)), FALSE)
    FROM (
        SELECT
            s,
            h,
            MIN(s) OVER (ORDER BY i ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_min
        FROM UNNEST(sofa, hr) WITH ORDINALITY AS u(s, h, i)
    ) x
$$;

DROP TABLE IF EXISTS sepsis.episode_rise;

CREATE TABLE sepsis.episode_rise AS
SELECT
    e.subject_id,
    e.hadm_id,
    e.t_inf,
    e.is_considered,
    e.starts_before_window,
    -- Critério 5: subida em qualquer hora da janela de avaliação.
    sepsis.sofa_rise(ARRAY_AGG(h.sofa ORDER BY h.hr), ARRAY_AGG(h.hr ORDER BY h.hr), NULL) AS rise_any,
    -- Rótulo: a hora com a subida começa no fim da janela de observação ou depois (hr >= 48, decisão 2A
    -- da autora em 29/10/2026). O SOFA dessa hora pode carregar medidas das 24 h anteriores.
    sepsis.sofa_rise(ARRAY_AGG(h.sofa ORDER BY h.hr), ARRAY_AGG(h.hr ORDER BY h.hr), 48) AS rise_after_window
FROM sepsis.suspected_infection e
JOIN sepsis.sofa_hourly h
  ON h.hadm_id = e.hadm_id
 -- Janela de avaliação: horas cujo fim cai entre t_inf − 48 h e t_inf + 24 h, limites incluídos
 -- (mesma regra da grade, sql/sofa_grid.sql).
 AND h.hour_end BETWEEN e.t_inf - INTERVAL '48 hours' AND e.t_inf + INTERVAL '24 hours'
WHERE e.is_considered OR e.starts_before_window      -- os outros episódios não entram no rótulo nem no critério 5
GROUP BY e.subject_id, e.hadm_id, e.t_inf, e.is_considered, e.starts_before_window;

DROP TABLE IF EXISTS sepsis.cohort_final;

CREATE TABLE sepsis.cohort_final AS
WITH early_sepsis AS (
    -- Critério 5: episódio que começa antes de t0 + 48 h (inclusive antes de t0) com subida do SOFA.
    SELECT DISTINCT subject_id
    FROM sepsis.episode_rise
    WHERE starts_before_window AND rise_any
),
hos AS (
    -- Passo 4: o início da HOS é o t_inf do primeiro episódio considerado com subida depois da janela.
    SELECT subject_id, MIN(t_inf) AS t_hos
    FROM sepsis.episode_rise
    WHERE is_considered AND rise_after_window
    GROUP BY subject_id
)
SELECT
    c.*,
    (h.t_hos IS NOT NULL)::int::smallint AS y,                -- 1 = HOS; 0 = demais, inclusive alta ou óbito cedo
    h.t_hos
FROM sepsis.cohort c
LEFT JOIN hos h ON h.subject_id = c.subject_id
WHERE c.subject_id NOT IN (SELECT subject_id FROM early_sepsis);

ALTER TABLE sepsis.cohort_final ADD PRIMARY KEY (subject_id);
