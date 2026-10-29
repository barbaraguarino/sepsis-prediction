-- SOFA horário, parte 1: grade de horas em que o SOFA é calculado.
-- §10 do Planejamento (rótulo, passo 3): o SOFA é calculado de hora em hora na janela de avaliação,
-- de 48 h antes a 24 h depois do início de cada episódio de infecção suspeita (SEYMOUR et al., 2016).
-- §13 e A-39: as horas cobrem a internação inteira, não só a UTI.
-- Depende de sepsis.cohort e sepsis.suspected_infection.
--
-- Saída: sepsis.sofa_grid, uma linha por paciente e hora, sem repetir horas de janelas que se sobrepõem.
--   hr:       número da hora contado a partir da admissão (t0 = ADMITTIME); a hora hr vai de
--             t0 + hr h a t0 + (hr + 1) h. Pode ser negativo quando a janela começa antes de t0.
--   hour_end: fim da hora. O SOFA da hora usa o pior valor de cada componente registrado nas 24 h
--             que terminam em hour_end (parte 2).
-- Só entram as horas que alguma janela de avaliação usa: o resultado do rótulo é o mesmo de calcular
-- a internação inteira, com muito menos horas (decisão da autora em 29/10/2026).

DROP TABLE IF EXISTS sepsis.sofa_grid;

CREATE TABLE sepsis.sofa_grid AS
WITH windows AS (
    -- Janela de avaliação de cada episódio, nos dois carimbos (rótulo e critério 5).
    SELECT
        s.subject_id,
        s.hadm_id,
        c.admittime,
        LEAST(c.dischtime, c.deathtime) AS hosp_end,   -- alta ou óbito, o que vier primeiro
        s.t_inf - INTERVAL '48 hours' AS win_start,
        s.t_inf + INTERVAL '24 hours' AS win_end
    FROM sepsis.suspected_infection s
    JOIN sepsis.cohort c ON c.hadm_id = s.hadm_id
),
hours AS (
    -- Todas as horas cujo fim cai dentro da janela: win_start <= hour_end <= win_end.
    -- k = hr + 1 é o número de horas inteiras entre t0 e o fim da hora.
    SELECT
        w.subject_id,
        w.hadm_id,
        w.admittime,
        w.hosp_end,
        k - 1 AS hr
    FROM windows w
    CROSS JOIN LATERAL generate_series(
        CEIL(EXTRACT(EPOCH FROM (w.win_start - w.admittime)) / 3600.0)::int,
        FLOOR(EXTRACT(EPOCH FROM (w.win_end - w.admittime)) / 3600.0)::int
    ) AS k
)
SELECT DISTINCT
    subject_id,
    hadm_id,
    hr,
    admittime + (hr + 1) * INTERVAL '1 hour' AS hour_end
FROM hours
-- A hora precisa ter começado antes da alta ou do óbito: depois disso não há SOFA a calcular.
WHERE admittime + hr * INTERVAL '1 hour' < hosp_end;

ALTER TABLE sepsis.sofa_grid ADD PRIMARY KEY (hadm_id, hr);
