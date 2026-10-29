-- Notas clínicas disponíveis na janela de observação: §10 (Entradas, texto) e §13 (Notas clínicas) do Planejamento.
-- Depende de sepsis.cohort_final (sql/label.sql).
--
-- Momento de disponibilidade: o maior entre CHARTTIME e STORETIME. Sem STORETIME, a nota só é considerada
-- disponível no fim do dia em que foi registrada (CHARTDATE + 1 dia, à meia-noite), mesmo que tenha CHARTTIME.
-- Entra a nota disponível em [t0, t0 + 48 h), da internação incluída (hadm_id), não marcada como erro
-- (ISERROR = '1') e de categoria candidata: todas, exceto o resumo de alta (QIN et al., 2021).
--
-- Saída: sepsis.notes_window, uma linha por nota, sem o texto (o texto é lido do mimiciii.noteevents
-- pelo row_id, só na memória do Python, e nunca exibido).

DROP TABLE IF EXISTS sepsis.notes_window;

CREATE TABLE sepsis.notes_window AS
SELECT
    n.row_id,
    c.subject_id,
    c.hadm_id,
    n.category,
    CASE
        WHEN n.storetime IS NULL THEN n.chartdate + INTERVAL '1 day'
        ELSE GREATEST(n.charttime, n.storetime)        -- GREATEST ignora o CHARTTIME nulo
    END AS available_at
FROM sepsis.cohort_final c
JOIN mimiciii.noteevents n ON n.hadm_id = c.hadm_id
WHERE n.iserror IS DISTINCT FROM '1'
  AND n.category <> 'Discharge summary';

-- O filtro da janela vem depois, sobre o momento de disponibilidade já calculado.
DELETE FROM sepsis.notes_window w
USING sepsis.cohort_final c
WHERE c.subject_id = w.subject_id
  AND NOT (w.available_at >= c.admittime AND w.available_at < c.admittime + INTERVAL '48 hours');

ALTER TABLE sepsis.notes_window ADD PRIMARY KEY (row_id);
CREATE INDEX ON sepsis.notes_window (subject_id);
