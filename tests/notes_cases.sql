-- Teste de sql/notes.sql, parte 2: as notas que entram na janela têm de ser exatamente as esperadas.
-- Casos em tests/notes_setup.sql. Resultado esperado: falhas = 0.
WITH expected(row_id) AS (VALUES (1), (3), (5), (9), (10)),
got AS (SELECT row_id FROM notes_test.notes_window),
diff AS (
    SELECT row_id, 'faltou' AS kind FROM expected EXCEPT SELECT row_id, 'faltou' FROM got
    UNION ALL
    SELECT row_id, 'sobrou' FROM got EXCEPT SELECT row_id, 'sobrou' FROM expected
)
SELECT 11                                                    AS casos,
       (SELECT COUNT(*) FROM diff)                           AS falhas,
       (SELECT STRING_AGG(kind || ' ' || row_id, ', ' ORDER BY row_id) FROM diff) AS quais
