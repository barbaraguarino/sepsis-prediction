-- Variáveis estruturadas na janela de observação: §10 (Entradas, Janelas de tempo) e §13 (Variáveis
-- estruturadas, tabela do pior valor) do Planejamento.
-- Depende de sepsis.cohort_final (sql/label.sql) e das tabelas do mimiciii_derived (commit no README).
--
-- Janela de observação: [t0, t0 + 48 h), com t0 = ADMITTIME. Nenhum registro com horário igual ou
-- posterior ao momento da predição (t0 + 48 h) entra. Os registros entram pelo horário de medição
-- (CHARTTIME) ou, nos intervalos (ventilação, infusões), pela sobreposição com a janela (§10).
-- Os limites de valores impossíveis já vêm aplicados nas tabelas pivoted_* do mimic-code; valores
-- extremos, mas possíveis, ficam como estão (§13). Nenhum filtro adicional.
--
-- Saída: sepsis.features, uma linha por paciente da coorte final. Coluna nula = sem registro na janela
-- (fica ausente no XGBoost, §13). resprate_max e sysbp_min são só para o qSOFA, não são entradas (§10).

DROP TABLE IF EXISTS sepsis.features;

CREATE TEMP TABLE fw ON COMMIT DROP AS
SELECT subject_id, hadm_id, admittime AS t0, admittime + INTERVAL '48 hours' AS t_pred
FROM sepsis.cohort_final;

-- Passagens pela UTI da internação incluída: sinais vitais, Glasgow, urina, ventilação e infusões
-- são registrados por icustay_id.
CREATE TEMP TABLE fw_icu ON COMMIT DROP AS
SELECT fw.subject_id, fw.hadm_id, fw.t0, fw.t_pred, ie.icustay_id, ie.intime, ie.outtime
FROM fw
JOIN mimiciii.icustays ie ON ie.hadm_id = fw.hadm_id;

CREATE INDEX ON fw (hadm_id);
CREATE INDEX ON fw_icu (icustay_id);
CREATE INDEX ON fw_icu (hadm_id);
ANALYZE fw;
ANALYZE fw_icu;

CREATE TABLE sepsis.features AS
WITH labs AS (
    -- Plaquetas (mínimo), bilirrubina e creatinina (máximo). Exames ligados pela internação (hadm_id).
    SELECT fw.subject_id,
           MIN(l.platelet)   AS platelet_min,
           MAX(l.bilirubin)  AS bilirubin_max,
           MAX(l.creatinine) AS creatinine_max
    FROM fw
    JOIN mimiciii_derived.pivoted_lab l
      ON l.hadm_id = fw.hadm_id
     AND l.charttime >= fw.t0 AND l.charttime < fw.t_pred
    GROUP BY fw.subject_id
),
bg AS (
    -- Gasometrias arteriais da janela. A FiO2 do par é a mesma usada na razão do pivoted_bg_art:
    -- a da gasometria ou, na falta dela, a do prontuário das 4 h anteriores.
    SELECT fw.subject_id, b.charttime, b.po2,
           COALESCE(b.fio2, b.fio2_chartevents) AS fio2,
           b.pao2fio2ratio
    FROM fw
    JOIN mimiciii_derived.pivoted_bg_art b
      ON b.hadm_id = fw.hadm_id
     AND b.charttime >= fw.t0 AND b.charttime < fw.t_pred
),
bg_pair AS (
    -- Par com a menor razão PaO2/FiO2 (§13). Empate: a gasometria mais antiga, só para ser determinístico.
    SELECT DISTINCT ON (subject_id) subject_id, po2, fio2
    FROM bg
    WHERE pao2fio2ratio IS NOT NULL
    ORDER BY subject_id, pao2fio2ratio, charttime
),
bg_sep AS (
    -- Sem nenhum par completo: a menor PaO2 e a maior FiO2, tomadas separadamente (§13).
    SELECT subject_id, MIN(po2) AS po2_min, MAX(fio2) AS fio2_max
    FROM bg
    GROUP BY subject_id
),
vent AS (
    -- Suporte respiratório: algum intervalo de ventilação mecânica se sobrepõe à janela.
    SELECT DISTINCT fi.subject_id
    FROM fw_icu fi
    JOIN mimiciii_derived.ventilation_durations vd
      ON vd.icustay_id = fi.icustay_id
     AND vd.starttime < fi.t_pred AND vd.endtime > fi.t0
),
vitals AS (
    -- Pressão arterial média (mínimo); frequência respiratória (máximo) e PAS (mínimo) só para o qSOFA.
    SELECT fi.subject_id,
           MIN(v.meanbp)   AS meanbp_min,
           MAX(v.resprate) AS resprate_max,
           MIN(v.sysbp)    AS sysbp_min
    FROM fw_icu fi
    JOIN mimiciii_derived.pivoted_vital v
      ON v.icustay_id = fi.icustay_id
     AND v.charttime >= fi.t0 AND v.charttime < fi.t_pred
    GROUP BY fi.subject_id
),
gcs AS (
    -- Glasgow (mínimo do total). pivoted_gcs já aplica a regra dos intubados e o preenchimento pelo
    -- último valor das 6 h anteriores, que só olha para trás.
    SELECT fi.subject_id, MIN(g.gcs) AS gcs_min
    FROM fw_icu fi
    JOIN mimiciii_derived.pivoted_gcs g
      ON g.icustay_id = fi.icustay_id
     AND g.charttime >= fi.t0 AND g.charttime < fi.t_pred
    GROUP BY fi.subject_id
),
vaso AS (
    -- Uma variável por fármaco: a maior dose (µg/kg/min) entre os trechos de infusão que se sobrepõem
    -- à janela por pelo menos 1 h (§13). Sem infusão, vale 0 (no SELECT final).
    SELECT fi.subject_id,
           MAX(d.vaso_rate) FILTER (WHERE d.drug = 'dopamine')       AS dopamine_max,
           MAX(d.vaso_rate) FILTER (WHERE d.drug = 'dobutamine')     AS dobutamine_max,
           MAX(d.vaso_rate) FILTER (WHERE d.drug = 'epinephrine')    AS epinephrine_max,
           MAX(d.vaso_rate) FILTER (WHERE d.drug = 'norepinephrine') AS norepinephrine_max
    FROM (
        SELECT icustay_id, starttime, endtime, vaso_rate, 'dopamine' AS drug FROM mimiciii_derived.dopamine_dose
        UNION ALL
        SELECT icustay_id, starttime, endtime, vaso_rate, 'dobutamine' FROM mimiciii_derived.dobutamine_dose
        UNION ALL
        SELECT icustay_id, starttime, endtime, vaso_rate, 'epinephrine' FROM mimiciii_derived.epinephrine_dose
        UNION ALL
        SELECT icustay_id, starttime, endtime, vaso_rate, 'norepinephrine' FROM mimiciii_derived.norepinephrine_dose
    ) d
    JOIN fw_icu fi ON fi.icustay_id = d.icustay_id
    WHERE d.vaso_rate IS NOT NULL
      AND LEAST(d.endtime, fi.t_pred) - GREATEST(d.starttime, fi.t0) >= INTERVAL '1 hour'
    GROUP BY fi.subject_id
),
uo_bucket AS (
    -- Débito urinário por hora hr contada a partir de t0, como no rótulo (sql/sofa_components.sql).
    SELECT fi.subject_id, fi.hadm_id, fi.t0,
           FLOOR(EXTRACT(EPOCH FROM (u.charttime - fi.t0)) / 3600)::int AS hr,
           SUM(u.urineoutput) AS uo_sum
    FROM fw_icu fi
    JOIN mimiciii_derived.pivoted_uo u
      ON u.icustay_id = fi.icustay_id
     AND u.charttime >= fi.t0 AND u.charttime < fi.t_pred
    WHERE u.urineoutput IS NOT NULL
    GROUP BY 1, 2, 3, 4
),
uo_24h AS (
    -- Somas de 24 h que ficam inteiras dentro da janela: horas hr = 23 a 47, cada uma juntando os baldes
    -- hr − 23 a hr, ou seja [t0 + hr − 23 h, t0 + hr + 1 h). Pela regra do rótulo (A-40), a soma só vale
    -- quando essas 24 h ficam inteiras dentro de uma passagem pela UTI.
    SELECT f.subject_id, h.hr, SUM(b.uo_sum) AS uo_24h
    FROM fw f
    CROSS JOIN generate_series(23, 47) AS h(hr)
    LEFT JOIN uo_bucket b
           ON b.subject_id = f.subject_id
          AND b.hr BETWEEN h.hr - 23 AND h.hr
    WHERE EXISTS (
        SELECT 1 FROM fw_icu fi
        WHERE fi.subject_id = f.subject_id
          AND fi.intime  <= f.t0 + (h.hr - 23) * INTERVAL '1 hour'
          AND fi.outtime >= f.t0 + (h.hr + 1) * INTERVAL '1 hour'
    )
    GROUP BY f.subject_id, h.hr
),
uo AS (
    -- Soma de 24 h sem nenhum registro de urina fica sem medida, como no rótulo; o MIN ignora os nulos.
    SELECT subject_id, MIN(uo_24h) AS urineoutput_24h_min
    FROM uo_24h
    GROUP BY subject_id
)
SELECT
    c.subject_id,
    c.hadm_id,
    c.age_years,
    (p.gender = 'M')::int::smallint                       AS is_male,
    COALESCE(bp.po2, bs.po2_min)                          AS pao2,
    CASE WHEN bp.subject_id IS NOT NULL THEN bp.fio2 ELSE bs.fio2_max END AS fio2,
    (v.subject_id IS NOT NULL)::int::smallint             AS mech_vent,
    l.platelet_min,
    l.bilirubin_max,
    vi.meanbp_min,
    COALESCE(va.dopamine_max, 0)                          AS dopamine_max,
    COALESCE(va.dobutamine_max, 0)                        AS dobutamine_max,
    COALESCE(va.epinephrine_max, 0)                       AS epinephrine_max,
    COALESCE(va.norepinephrine_max, 0)                    AS norepinephrine_max,
    g.gcs_min,
    l.creatinine_max,
    u.urineoutput_24h_min,
    vi.resprate_max,                                      -- só qSOFA
    vi.sysbp_min                                          -- só qSOFA
FROM sepsis.cohort_final c
JOIN mimiciii.patients p ON p.subject_id = c.subject_id
LEFT JOIN labs    l  ON l.subject_id  = c.subject_id
LEFT JOIN bg_pair bp ON bp.subject_id = c.subject_id
LEFT JOIN bg_sep  bs ON bs.subject_id = c.subject_id
LEFT JOIN vent    v  ON v.subject_id  = c.subject_id
LEFT JOIN vitals  vi ON vi.subject_id = c.subject_id
LEFT JOIN gcs     g  ON g.subject_id  = c.subject_id
LEFT JOIN vaso    va ON va.subject_id = c.subject_id
LEFT JOIN uo      u  ON u.subject_id  = c.subject_id;

ALTER TABLE sepsis.features ADD PRIMARY KEY (subject_id);
