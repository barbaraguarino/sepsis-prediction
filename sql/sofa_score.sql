-- SOFA horário, parte 3: pontuação de cada sistema (0 a 4) e SOFA total por hora.
-- §13 do Planejamento: mesmas regras de pontuação do pivoted_sofa do mimic-code. Os cortes abaixo são
-- copiados, na mesma ordem, do bloco "Calculate the final score" de
-- mimic-iii/concepts_postgres/pivot/pivoted_sofa.sql (commit no README).
-- Depende de sepsis.sofa_components (sql/sofa_components.sql).
--
-- Cada sistema é uma função, para poder ser testada com valores inventados, sem dados de pacientes.
-- A função devolve nulo quando o sistema não tem nenhuma medida; no total, nulo vale 0 (§13).
--
-- Saída: sepsis.sofa_hourly, uma linha por hora da grade, com as seis notas e o SOFA total.

-- Respiratório: 3 e 4 pontos só com ventilação mecânica no horário da gasometria.
CREATE OR REPLACE FUNCTION sepsis.sofa_respiration(pafi_vent float8, pafi_novent float8)
RETURNS smallint LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE
        WHEN pafi_vent < 100 THEN 4
        WHEN pafi_vent < 200 THEN 3
        WHEN pafi_novent < 300 THEN 2
        WHEN pafi_novent < 400 THEN 1
        WHEN COALESCE(pafi_vent, pafi_novent) IS NULL THEN NULL
        ELSE 0
    END::smallint
$$;

-- Coagulação: plaquetas (mil/µL).
CREATE OR REPLACE FUNCTION sepsis.sofa_coagulation(platelet float8)
RETURNS smallint LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE
        WHEN platelet < 20 THEN 4
        WHEN platelet < 50 THEN 3
        WHEN platelet < 100 THEN 2
        WHEN platelet < 150 THEN 1
        WHEN platelet IS NULL THEN NULL
        ELSE 0
    END::smallint
$$;

-- Fígado: bilirrubina (mg/dL).
CREATE OR REPLACE FUNCTION sepsis.sofa_liver(bilirubin float8)
RETURNS smallint LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE
        WHEN bilirubin >= 12.0 THEN 4
        WHEN bilirubin >= 6.0 THEN 3
        WHEN bilirubin >= 2.0 THEN 2
        WHEN bilirubin >= 1.2 THEN 1
        WHEN bilirubin IS NULL THEN NULL
        ELSE 0
    END::smallint
$$;

-- Cardiovascular: doses em µg/kg/min e PAM em mmHg. Qualquer dose de epinefrina ou norepinefrina
-- vale pelo menos 3 pontos, como no pivoted_sofa.
CREATE OR REPLACE FUNCTION sepsis.sofa_cardiovascular(
    meanbp float8, dopamine float8, dobutamine float8, epinephrine float8, norepinephrine float8)
RETURNS smallint LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE
        WHEN dopamine > 15 OR epinephrine > 0.1 OR norepinephrine > 0.1 THEN 4
        WHEN dopamine > 5 OR epinephrine <= 0.1 OR norepinephrine <= 0.1 THEN 3
        WHEN dopamine > 0 OR dobutamine > 0 THEN 2
        WHEN meanbp < 70 THEN 1
        WHEN COALESCE(meanbp, dopamine, dobutamine, epinephrine, norepinephrine) IS NULL THEN NULL
        ELSE 0
    END::smallint
$$;

-- Sistema nervoso central: Escala de Coma de Glasgow.
CREATE OR REPLACE FUNCTION sepsis.sofa_cns(gcs float8)
RETURNS smallint LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE
        WHEN gcs >= 13 AND gcs <= 14 THEN 1
        WHEN gcs >= 10 AND gcs <= 12 THEN 2
        WHEN gcs >= 6 AND gcs <= 9 THEN 3
        WHEN gcs < 6 THEN 4
        WHEN gcs IS NULL THEN NULL
        ELSE 0
    END::smallint
$$;

-- Rim: creatinina (mg/dL) ou débito urinário de 24 h (mL), o que der a nota maior.
-- O débito urinário só existe quando as 24 h ficam inteiras numa passagem pela UTI (A-40, parte 2).
CREATE OR REPLACE FUNCTION sepsis.sofa_renal(creatinine float8, urineoutput_24h float8)
RETURNS smallint LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE
        WHEN creatinine >= 5.0 THEN 4
        WHEN urineoutput_24h < 200 THEN 4
        WHEN creatinine >= 3.5 AND creatinine < 5.0 THEN 3
        WHEN urineoutput_24h < 500 THEN 3
        WHEN creatinine >= 2.0 AND creatinine < 3.5 THEN 2
        WHEN creatinine >= 1.2 AND creatinine < 2.0 THEN 1
        WHEN COALESCE(urineoutput_24h, creatinine) IS NULL THEN NULL
        ELSE 0
    END::smallint
$$;

DROP TABLE IF EXISTS sepsis.sofa_hourly;

CREATE TABLE sepsis.sofa_hourly AS
SELECT
    subject_id, hadm_id, hr, hour_end,
    respiration, coagulation, liver, cardiovascular, cns, renal,
    -- SOFA total: sistema sem medida vale 0 ponto (§13, como no pivoted_sofa).
    (COALESCE(respiration, 0) + COALESCE(coagulation, 0) + COALESCE(liver, 0)
     + COALESCE(cardiovascular, 0) + COALESCE(cns, 0) + COALESCE(renal, 0))::smallint AS sofa
FROM (
    SELECT
        c.subject_id, c.hadm_id, c.hr, c.hour_end,
        sepsis.sofa_respiration(c.pao2fio2_vent_min, c.pao2fio2_novent_min) AS respiration,
        sepsis.sofa_coagulation(c.platelet_min) AS coagulation,
        sepsis.sofa_liver(c.bilirubin_max) AS liver,
        sepsis.sofa_cardiovascular(c.meanbp_min, c.rate_dopamine, c.rate_dobutamine,
                                   c.rate_epinephrine, c.rate_norepinephrine) AS cardiovascular,
        sepsis.sofa_cns(c.gcs_min) AS cns,
        sepsis.sofa_renal(c.creatinine_max, c.urineoutput_24h) AS renal
    FROM sepsis.sofa_components c
) s;

ALTER TABLE sepsis.sofa_hourly ADD PRIMARY KEY (hadm_id, hr);
