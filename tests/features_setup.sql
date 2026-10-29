-- Teste de sql/features.sql, parte 1: tabelas inventadas no schema features_test, sem dados de pacientes.
-- O notebook roda sql/features.sql trocando os schemas mimiciii, mimiciii_derived e sepsis por features_test
-- e depois confere o resultado com tests/features_cases.sql.
-- t0 = 2100-01-01 00:00; momento da predição = 2100-01-03 00:00 (t0 + 48 h).
--
-- Paciente 1: UTI de t0 − 1 h a t0 + 72 h; registros dentro, fora e nos limites da janela.
-- Paciente 2: UTI só de t0 + 40 h em diante; sem exames, gasometria sem FiO2, ventilação começando em t0 + 48 h.
-- Paciente 3: está nas tabelas, mas não na coorte final; não pode aparecer na saída.

DROP SCHEMA IF EXISTS features_test CASCADE;
CREATE SCHEMA features_test;
SET LOCAL search_path TO features_test;

CREATE TABLE cohort_final (subject_id int, hadm_id int, admittime timestamp, age_years int);
INSERT INTO cohort_final VALUES
    (1, 101, '2100-01-01 00:00', 70),
    (2, 102, '2100-01-01 00:00', 40);

CREATE TABLE patients (subject_id int, gender text);
INSERT INTO patients VALUES (1, 'M'), (2, 'F'), (3, 'M');

CREATE TABLE icustays (hadm_id int, icustay_id int, intime timestamp, outtime timestamp);
INSERT INTO icustays VALUES
    (101, 1001, '2099-12-31 23:00', '2100-01-04 00:00'),
    (102, 1002, '2100-01-02 16:00', '2100-01-05 04:00'),
    (103, 1003, '2099-12-31 23:00', '2100-01-04 00:00');

CREATE TABLE pivoted_lab (hadm_id int, charttime timestamp, platelet float8, bilirubin float8, creatinine float8);
INSERT INTO pivoted_lab VALUES
    (101, '2099-12-31 23:00', 5,    NULL, NULL),   -- antes de t0: fora
    (101, '2100-01-01 00:00', NULL, 2.0,  NULL),   -- exatamente em t0: dentro
    (101, '2100-01-01 01:00', 200,  NULL, 1.0),
    (101, '2100-01-02 23:59', 50,   NULL, NULL),   -- último minuto da janela: dentro
    (101, '2100-01-03 00:00', 10,   20.0, 9.0),    -- exatamente no momento da predição: fora
    (103, '2100-01-01 05:00', 1,    30.0, 9.0);

CREATE TABLE pivoted_bg_art (hadm_id int, charttime timestamp, po2 float8, fio2 float8,
                             fio2_chartevents float8, pao2fio2ratio float8);
INSERT INTO pivoted_bg_art VALUES
    (101, '2100-01-01 02:00', 80, 50,   NULL, 160),
    (101, '2100-01-01 03:00', 60, NULL, 40,   150),  -- menor razão; FiO2 do prontuário
    (101, '2100-01-03 00:00', 40, 100,  NULL, 40),   -- no momento da predição: fora
    (102, '2100-01-02 17:00', 90, NULL, NULL, NULL),
    (102, '2100-01-02 18:00', 70, NULL, NULL, NULL); -- sem par completo: menor PaO2, FiO2 ausente

CREATE TABLE ventilation_durations (icustay_id int, starttime timestamp, endtime timestamp);
INSERT INTO ventilation_durations VALUES
    (1001, '2100-01-02 23:00', '2100-01-03 12:00'),  -- sobrepõe a última hora: 1
    (1002, '2100-01-03 00:00', '2100-01-03 02:00');  -- começa no momento da predição: 0

CREATE TABLE pivoted_vital (icustay_id int, charttime timestamp, meanbp float8, resprate float8, sysbp float8);
INSERT INTO pivoted_vital VALUES
    (1001, '2100-01-01 10:00', 65,   30,   90),
    (1001, '2100-01-03 00:00', 40,   50,   60);      -- fora

CREATE TABLE pivoted_gcs (icustay_id int, charttime timestamp, gcs float8);
INSERT INTO pivoted_gcs VALUES
    (1001, '2099-12-31 23:30', 3),                   -- antes de t0: fora
    (1001, '2100-01-01 05:00', 8);

CREATE TABLE norepinephrine_dose (icustay_id int, starttime timestamp, endtime timestamp, vaso_rate float8);
INSERT INTO norepinephrine_dose VALUES
    (1001, '2099-12-31 22:00', '2100-01-01 00:30', 0.5),  -- só 30 min na janela: não conta
    (1001, '2100-01-01 10:00', '2100-01-01 11:00', 0.1),  -- exatamente 1 h: conta
    (1001, '2100-01-02 23:00', '2100-01-03 01:00', 0.3);  -- 1 h dentro da janela: conta (maior)
CREATE TABLE epinephrine_dose (LIKE norepinephrine_dose);
INSERT INTO epinephrine_dose VALUES
    (1001, '2100-01-01 20:00', '2100-01-01 20:50', 1.0);  -- 50 min: não conta, vale 0
CREATE TABLE dopamine_dose (LIKE norepinephrine_dose);
CREATE TABLE dobutamine_dose (LIKE norepinephrine_dose);

CREATE TABLE pivoted_uo (icustay_id int, charttime timestamp, urineoutput float8);
INSERT INTO pivoted_uo VALUES
    -- Paciente 1: somas de 24 h completas nas horas 23 a 47: hora 23 = 600, horas 24 a 46 = 100, hora 47 = 50.
    (1001, '2100-01-01 00:30', 500),
    (1001, '2100-01-01 23:30', 100),
    (1001, '2100-01-02 23:30', 50),
    (1001, '2100-01-03 00:00', 9999),                     -- fora
    -- Paciente 2: entra na UTI em t0 + 40 h; nenhuma soma de 24 h completa na janela: ausente.
    (1002, '2100-01-02 18:00', 300);
