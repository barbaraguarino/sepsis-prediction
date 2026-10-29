-- SOFA horário, parte 2: pior valor de cada componente nas 24 h anteriores a cada hora da grade.
-- §10 do Planejamento (rótulo, passo 3): em cada hora, cada componente entra com o pior valor registrado
-- nas 24 horas anteriores (HAQ et al., 2026). §13: convenções do mimic-code e divergências A-39 e A-40.
-- Depende de sepsis.cohort, sepsis.sofa_grid e das tabelas do mimiciii_derived (commit no README).
--
-- Método: cada registro vai para o "balde" da hora em que caiu, contada a partir da admissão
-- (hr = parte inteira de (horário − ADMITTIME) em horas); cada balde guarda o pior valor da hora.
-- A hora hr da grade junta os baldes hr − 23 a hr, que cobrem exatamente [hour_end − 24 h, hour_end).
-- Os limites de valores impossíveis já vêm aplicados nas tabelas pivoted_* do mimic-code (§13).
--
-- Saída: sepsis.sofa_components, uma linha por hora da grade, uma coluna por medida (nula = sem medida).

DROP TABLE IF EXISTS sepsis.sofa_components;

-- Internações da grade, com t0, e as passagens pela UTI de cada uma (todas valem para o rótulo, §11).
CREATE TEMP TABLE grid_hadm ON COMMIT DROP AS
SELECT DISTINCT g.hadm_id, c.admittime
FROM sepsis.sofa_grid g
JOIN sepsis.cohort c ON c.hadm_id = g.hadm_id;

CREATE TEMP TABLE grid_icu ON COMMIT DROP AS
SELECT h.hadm_id, h.admittime, ie.icustay_id, ie.intime, ie.outtime
FROM grid_hadm h
JOIN mimiciii.icustays ie ON ie.hadm_id = h.hadm_id;

-- Intervalos de ventilação mecânica das passagens pela UTI dessas internações.
CREATE TEMP TABLE grid_vent ON COMMIT DROP AS
SELECT gi.hadm_id, vd.starttime, vd.endtime
FROM grid_icu gi
JOIN mimiciii_derived.ventilation_durations vd ON vd.icustay_id = gi.icustay_id;

-- Índices: sem eles, as conferências por internação varrem as tabelas inteiras a cada linha.
CREATE INDEX ON grid_hadm (hadm_id);
CREATE INDEX ON grid_icu (hadm_id);
CREATE INDEX ON grid_icu (icustay_id);
CREATE INDEX ON grid_vent (hadm_id);
ANALYZE grid_hadm;
ANALYZE grid_icu;
ANALYZE grid_vent;

CREATE TEMP TABLE buckets ON COMMIT DROP AS
WITH labs AS (
    -- Plaquetas (menor), bilirrubina e creatinina (maiores). Exames ligados pela internação (hadm_id),
    -- dentro e fora da UTI; exames sem hadm_id não entram (§13).
    SELECT l.hadm_id,
           FLOOR(EXTRACT(EPOCH FROM (l.charttime - h.admittime)) / 3600)::int AS hr,
           MIN(l.platelet) AS platelet_min,
           MAX(l.bilirubin) AS bilirubin_max,
           MAX(l.creatinine) AS creatinine_max
    FROM mimiciii_derived.pivoted_lab l
    JOIN grid_hadm h ON h.hadm_id = l.hadm_id
    GROUP BY 1, 2
),
pafi AS (
    -- PaO2/FiO2 só de gasometria arterial (pivoted_bg_art já filtra: marcada como arterial ou com
    -- probabilidade > 0,75; FiO2 da gasometria ou a última das 4 h anteriores; §13).
    -- Separada em "com ventilação mecânica" e "sem", pelo horário da gasometria dentro de um
    -- intervalo de ventilation_durations, como no pivoted_sofa: as notas 3 e 4 exigem suporte.
    SELECT bg.hadm_id,
           FLOOR(EXTRACT(EPOCH FROM (bg.charttime - h.admittime)) / 3600)::int AS hr,
           MIN(bg.pao2fio2ratio) FILTER (WHERE v.vent)     AS pao2fio2_vent_min,
           MIN(bg.pao2fio2ratio) FILTER (WHERE NOT v.vent) AS pao2fio2_novent_min
    FROM mimiciii_derived.pivoted_bg_art bg
    JOIN grid_hadm h ON h.hadm_id = bg.hadm_id
    CROSS JOIN LATERAL (
        SELECT EXISTS (
            SELECT 1
            FROM grid_vent gv
            WHERE gv.hadm_id = bg.hadm_id
              AND bg.charttime >= gv.starttime
              AND bg.charttime <= gv.endtime
        ) AS vent
    ) v
    WHERE bg.pao2fio2ratio IS NOT NULL
    GROUP BY 1, 2
),
vitals AS (
    -- Pressão arterial média (menor). Registrada na UTI.
    SELECT gi.hadm_id,
           FLOOR(EXTRACT(EPOCH FROM (vi.charttime - gi.admittime)) / 3600)::int AS hr,
           MIN(vi.meanbp) AS meanbp_min
    FROM mimiciii_derived.pivoted_vital vi
    JOIN grid_icu gi ON gi.icustay_id = vi.icustay_id
    WHERE vi.meanbp IS NOT NULL
    GROUP BY 1, 2
),
gcs AS (
    -- Escala de Coma de Glasgow (menor). pivoted_gcs já considera 15 o intubado sem resposta verbal
    -- e preenche componentes ausentes com o último valor das 6 h anteriores (§13).
    SELECT gi.hadm_id,
           FLOOR(EXTRACT(EPOCH FROM (gc.charttime - gi.admittime)) / 3600)::int AS hr,
           MIN(gc.gcs) AS gcs_min
    FROM mimiciii_derived.pivoted_gcs gc
    JOIN grid_icu gi ON gi.icustay_id = gc.icustay_id
    WHERE gc.gcs IS NOT NULL
    GROUP BY 1, 2
),
uo AS (
    -- Débito urinário: soma por hora. A regra de 24 h completas na UTI (A-40) é aplicada adiante.
    SELECT gi.hadm_id,
           FLOOR(EXTRACT(EPOCH FROM (u.charttime - gi.admittime)) / 3600)::int AS hr,
           SUM(u.urineoutput) AS uo_sum
    FROM mimiciii_derived.pivoted_uo u
    JOIN grid_icu gi ON gi.icustay_id = u.icustay_id
    WHERE u.urineoutput IS NOT NULL
    GROUP BY 1, 2
),
vaso AS (
    -- Vasopressores e inotrópico: cada infusão [starttime, endtime) entra em todos os baldes que
    -- atravessa, com a sua dose (µg/kg/min; as tabelas *_dose já dividem pelo peso, §13).
    -- Pior valor = maior dose ativa em qualquer momento da hora.
    SELECT gi.hadm_id, d.drug,
           hr,
           MAX(d.vaso_rate) AS rate_max
    FROM (
        SELECT icustay_id, starttime, endtime, vaso_rate, 'dopamine' AS drug FROM mimiciii_derived.dopamine_dose
        UNION ALL
        SELECT icustay_id, starttime, endtime, vaso_rate, 'dobutamine' FROM mimiciii_derived.dobutamine_dose
        UNION ALL
        SELECT icustay_id, starttime, endtime, vaso_rate, 'epinephrine' FROM mimiciii_derived.epinephrine_dose
        UNION ALL
        SELECT icustay_id, starttime, endtime, vaso_rate, 'norepinephrine' FROM mimiciii_derived.norepinephrine_dose
    ) d
    JOIN grid_icu gi ON gi.icustay_id = d.icustay_id
    CROSS JOIN LATERAL generate_series(
        FLOOR(EXTRACT(EPOCH FROM (d.starttime - gi.admittime)) / 3600)::int,
        CEIL(EXTRACT(EPOCH FROM (d.endtime - gi.admittime)) / 3600)::int - 1
    ) AS hr
    WHERE d.vaso_rate IS NOT NULL
      AND d.endtime > d.starttime
    GROUP BY 1, 2, 3
)
SELECT hadm_id, hr,
       MIN(platelet_min) AS platelet_min, MAX(bilirubin_max) AS bilirubin_max,
       MAX(creatinine_max) AS creatinine_max,
       MIN(pao2fio2_vent_min) AS pao2fio2_vent_min, MIN(pao2fio2_novent_min) AS pao2fio2_novent_min,
       MIN(meanbp_min) AS meanbp_min, MIN(gcs_min) AS gcs_min, SUM(uo_sum) AS uo_sum,
       MAX(rate_dopamine) AS rate_dopamine, MAX(rate_dobutamine) AS rate_dobutamine,
       MAX(rate_epinephrine) AS rate_epinephrine, MAX(rate_norepinephrine) AS rate_norepinephrine
FROM (
    SELECT hadm_id, hr, platelet_min, bilirubin_max, creatinine_max, NULL::float8 AS pao2fio2_vent_min,
           NULL::float8 AS pao2fio2_novent_min, NULL::float8 AS meanbp_min, NULL::float8 AS gcs_min,
           NULL::float8 AS uo_sum, NULL::float8 AS rate_dopamine, NULL::float8 AS rate_dobutamine,
           NULL::float8 AS rate_epinephrine, NULL::float8 AS rate_norepinephrine
    FROM labs
    UNION ALL
    SELECT hadm_id, hr, NULL, NULL, NULL, pao2fio2_vent_min, pao2fio2_novent_min,
           NULL, NULL, NULL, NULL, NULL, NULL, NULL
    FROM pafi
    UNION ALL
    SELECT hadm_id, hr, NULL, NULL, NULL, NULL, NULL, meanbp_min, NULL, NULL, NULL, NULL, NULL, NULL
    FROM vitals
    UNION ALL
    SELECT hadm_id, hr, NULL, NULL, NULL, NULL, NULL, NULL, gcs_min, NULL, NULL, NULL, NULL, NULL
    FROM gcs
    UNION ALL
    SELECT hadm_id, hr, NULL, NULL, NULL, NULL, NULL, NULL, NULL, uo_sum, NULL, NULL, NULL, NULL
    FROM uo
    UNION ALL
    SELECT hadm_id, hr, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
           CASE WHEN drug = 'dopamine' THEN rate_max END,
           CASE WHEN drug = 'dobutamine' THEN rate_max END,
           CASE WHEN drug = 'epinephrine' THEN rate_max END,
           CASE WHEN drug = 'norepinephrine' THEN rate_max END
    FROM vaso
) u
GROUP BY hadm_id, hr;

CREATE INDEX ON buckets (hadm_id, hr);
ANALYZE buckets;

CREATE TABLE sepsis.sofa_components AS
SELECT
    g.subject_id,
    g.hadm_id,
    g.hr,
    g.hour_end,
    -- Pior valor nos 24 baldes que terminam na hora hr: [hour_end − 24 h, hour_end).
    MIN(b.pao2fio2_vent_min)   AS pao2fio2_vent_min,
    MIN(b.pao2fio2_novent_min) AS pao2fio2_novent_min,
    MIN(b.platelet_min)        AS platelet_min,
    MAX(b.bilirubin_max)       AS bilirubin_max,
    MIN(b.meanbp_min)          AS meanbp_min,
    MAX(b.rate_dopamine)       AS rate_dopamine,
    MAX(b.rate_dobutamine)     AS rate_dobutamine,
    MAX(b.rate_epinephrine)    AS rate_epinephrine,
    MAX(b.rate_norepinephrine) AS rate_norepinephrine,
    MIN(b.gcs_min)             AS gcs_min,
    MAX(b.creatinine_max)      AS creatinine_max,
    -- A-40: a soma de 24 h da urina só vale quando as 24 h ficam inteiras dentro de uma passagem pela UTI;
    -- caso contrário, o componente fica sem medida.
    CASE
        WHEN EXISTS (
            SELECT 1 FROM grid_icu gi
            WHERE gi.hadm_id = g.hadm_id
              AND gi.intime <= g.hour_end - INTERVAL '24 hours'
              AND gi.outtime >= g.hour_end
        )
        THEN SUM(b.uo_sum)
    END AS urineoutput_24h
FROM sepsis.sofa_grid g
LEFT JOIN buckets b
       ON b.hadm_id = g.hadm_id
      AND b.hr BETWEEN g.hr - 23 AND g.hr
GROUP BY g.subject_id, g.hadm_id, g.hr, g.hour_end;

ALTER TABLE sepsis.sofa_components ADD PRIMARY KEY (hadm_id, hr);
