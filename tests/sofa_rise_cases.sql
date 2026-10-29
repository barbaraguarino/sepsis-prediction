-- Teste da subida do SOFA (sepsis.sofa_rise, sql/label.sql) com sequências inventadas, sem dados de pacientes.
-- Cada caso traz o SOFA hora a hora, as horas e a exigência de hora mínima (nulo = critério 5).
-- Resultado esperado: falhas = 0.
WITH t(name, got, expected) AS (VALUES
    ('sobe 2 a partir do mínimo',       sepsis.sofa_rise('{0,1,2}', '{40,41,42}', NULL), TRUE),
    ('sobe só 1',                       sepsis.sofa_rise('{1,2,2}', '{40,41,42}', NULL), FALSE),
    ('constante alto (preexistente)',   sepsis.sofa_rise('{4,4,4}', '{40,41,42}', NULL), FALSE),
    ('primeira hora alta, sem anterior', sepsis.sofa_rise('{3}', '{40}', NULL), FALSE),
    ('cai e não volta',                 sepsis.sofa_rise('{5,3,1}', '{40,41,42}', NULL), FALSE),
    ('sobe antes do menor valor',       sepsis.sofa_rise('{1,4,0}', '{40,41,42}', NULL), TRUE),
    ('cai e sobe 2 depois',             sepsis.sofa_rise('{5,2,4}', '{40,41,42}', NULL), TRUE),
    ('subida na hora 47, mantida na 48', sepsis.sofa_rise('{0,2,2}', '{46,47,48}', 48), TRUE),
    ('subida só antes da hora 48',      sepsis.sofa_rise('{0,2,1}', '{46,47,48}', 48), FALSE),
    ('subida na hora 48',               sepsis.sofa_rise('{0,1,2}', '{46,47,48}', 48), TRUE),
    ('mínimo antes, subida depois',     sepsis.sofa_rise('{0,1,1,1,3}', '{10,20,30,47,60}', 48), TRUE),
    ('horas negativas',                 sepsis.sofa_rise('{0,2}', '{-3,-2}', NULL), TRUE),
    ('sequência vazia',                 sepsis.sofa_rise('{}', '{}', NULL), FALSE)
)
SELECT COUNT(*) AS casos,
       COUNT(*) FILTER (WHERE got IS DISTINCT FROM expected) AS falhas,
       STRING_AGG(name, ', ') FILTER (WHERE got IS DISTINCT FROM expected) AS quais
FROM t
