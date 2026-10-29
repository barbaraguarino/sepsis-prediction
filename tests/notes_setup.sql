-- Teste de sql/notes.sql, parte 1: notas inventadas no schema notes_test, sem dados de pacientes.
-- O notebook roda sql/notes.sql trocando os schemas mimiciii e sepsis por notes_test e confere com
-- tests/notes_cases.sql. t0 = 2100-01-01 00:00; momento da predição = 2100-01-03 00:00.
-- O texto fica vazio: a regra da janela não depende dele.

DROP SCHEMA IF EXISTS notes_test CASCADE;
CREATE SCHEMA notes_test;
SET LOCAL search_path TO notes_test;

CREATE TABLE cohort_final (subject_id int, hadm_id int, admittime timestamp);
INSERT INTO cohort_final VALUES (1, 101, '2100-01-01 00:00');

CREATE TABLE noteevents (row_id int, subject_id int, hadm_id int, chartdate timestamp, charttime timestamp,
                         storetime timestamp, category varchar, iserror char(1), text text);
INSERT INTO noteevents VALUES
    -- row_id, subject_id, hadm_id, chartdate, charttime, storetime, category, iserror: o que se espera
    (1,  1, 101, '2100-01-01', '2100-01-01 01:00', '2100-01-01 02:00', 'Nursing',           NULL, ''),  -- entra
    (2,  1, 101, '2100-01-02', '2100-01-02 23:00', '2100-01-03 01:00', 'Nursing',           NULL, ''),  -- salva depois da predição: fora
    (3,  1, 101, '2099-12-31', '2099-12-31 23:00', '2100-01-01 00:00', 'Physician ',        NULL, ''),  -- disponível exatamente em t0: entra
    (4,  1, 101, '2100-01-02', NULL,               NULL,               'Radiology',         NULL, ''),  -- sem STORETIME: fim do dia = t0 + 48 h, fora
    (5,  1, 101, '2100-01-01', '2100-01-01 08:00', NULL,               'ECG',               NULL, ''),  -- sem STORETIME: fim do dia 01/01, entra
    (6,  1, 101, '2100-01-01', '2100-01-01 03:00', '2100-01-01 04:00', 'Nursing',           '1',  ''),  -- marcada como erro: fora
    (7,  1, 101, '2100-01-01', '2100-01-01 03:00', '2100-01-01 04:00', 'Discharge summary', NULL, ''),  -- resumo de alta: fora
    (8,  1, 999, '2100-01-01', '2100-01-01 03:00', '2100-01-01 04:00', 'Nursing',           NULL, ''),  -- outra internação: fora
    (9,  1, 101, '2100-01-01', NULL,               '2100-01-01 03:00', 'Echo',              NULL, ''),  -- sem CHARTTIME, com STORETIME: entra
    (10, 1, 101, '2100-01-01', '2100-01-01 10:00', '2100-01-02 23:59', 'Nursing/other',     NULL, ''),  -- último minuto da janela: entra
    (11, 1, 101, '2099-12-31', '2099-12-31 20:00', '2099-12-31 22:00', 'Nursing',           NULL, '');  -- antes de t0: fora
