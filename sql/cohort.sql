-- Coorte do estudo: critérios 1 a 4 da §11 (Unidades de Análise) do Planejamento do Estudo.
-- O critério 5 (sepse iniciada antes do fim da janela) depende do rótulo e é aplicado na tarefa 5.5.
--
-- Saídas, no schema próprio do projeto (sepsis):
--   sepsis.first_icu: uma linha por paciente com passagem pela UTI (critério 1), com idade, Δt e
--                     marcações dos critérios 2 a 4. Guarda o Δt de todos os adultos, usado na
--                     verificação do marco temporal e na análise de sensibilidade (§11).
--   sepsis.cohort:    só os pacientes que passam nos critérios 1 a 4.

CREATE SCHEMA IF NOT EXISTS sepsis;

DROP TABLE IF EXISTS sepsis.cohort;
DROP TABLE IF EXISTS sepsis.first_icu;

CREATE TABLE sepsis.first_icu AS
WITH icu_ranked AS (
    -- Critério 1: numera as passagens pela UTI de cada paciente pela ordem de entrada (INTIME).
    -- O desempate por icustay_id só garante resultado determinístico se duas entradas tiverem o mesmo horário.
    SELECT
        ie.subject_id,
        ie.hadm_id,
        ie.icustay_id,
        ie.intime,
        ROW_NUMBER() OVER (PARTITION BY ie.subject_id ORDER BY ie.intime, ie.icustay_id) AS icu_seq
    FROM mimiciii.icustays ie
)
SELECT
    r.subject_id,
    r.hadm_id,                -- internação hospitalar que contém a primeira passagem pela UTI
    r.icustay_id,
    a.admittime,              -- t0, marco temporal (§11)
    r.intime,
    a.dischtime,
    a.deathtime,
    -- Critério 2: idade em anos completos na admissão (data de nascimento e ADMITTIME, §11).
    -- Quem tem mais de 89 anos aparece com ~300 anos (desidentificação) e passa no critério.
    -- Essas idades passam a valer 90, o menor valor compatível com a faixa (§13, extração da coorte).
    CASE
        WHEN EXTRACT(YEAR FROM AGE(a.admittime, p.dob)) >= 300 THEN 90
        ELSE EXTRACT(YEAR FROM AGE(a.admittime, p.dob))::int
    END AS age_years,
    -- Critério 3: Δt = INTIME − ADMITTIME, em horas; pode ser negativo.
    EXTRACT(EPOCH FROM (r.intime - a.admittime)) / 3600.0 AS delta_t_hours,
    -- Critério 4: óbito ou alta hospitalar antes de t0 + 48 h (janela de observação incompleta).
    -- DEATHTIME é nulo para quem não morreu na internação; a comparação com nulo dá falso no COALESCE.
    COALESCE(a.deathtime < a.admittime + INTERVAL '48 hours', FALSE)
        OR a.dischtime < a.admittime + INTERVAL '48 hours' AS left_before_48h
FROM icu_ranked r
JOIN mimiciii.admissions a ON a.hadm_id = r.hadm_id
JOIN mimiciii.patients p   ON p.subject_id = r.subject_id
WHERE r.icu_seq = 1;          -- só a primeira passagem; as demais internações do paciente são descartadas

CREATE TABLE sepsis.cohort AS
SELECT *
FROM sepsis.first_icu
WHERE age_years >= 18          -- critério 2
  AND delta_t_hours <= 48      -- critério 3 (inclui Δt negativo)
  AND NOT left_before_48h;     -- critério 4

ALTER TABLE sepsis.cohort ADD PRIMARY KEY (subject_id);
