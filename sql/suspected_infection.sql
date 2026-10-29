-- Episódios de infecção suspeita: passo 1 da definição operacional do rótulo (§10 do Planejamento do Estudo),
-- com as convenções da §13 (construção do rótulo) e as decisões A-31 a A-33.
-- Depende de sepsis.cohort (sql/cohort.sql) e dos catálogos de sql/catalogs/ (seção 3.2 do notebook).
--
-- Saída: sepsis.suspected_infection, uma linha por paciente e início de episódio (t_inf), com dois carimbos:
--   is_considered:        antibiótico e cultura a partir do fim da janela de observação e antes da alta ou do
--                         óbito (§10, passo 2). São os episódios avaliados para o rótulo.
--   starts_before_window: t_inf antes de t0 + 48 h, inclusive antes de t0. Usado no critério 5 da coorte (§11).

DROP TABLE IF EXISTS sepsis.suspected_infection;

CREATE TABLE sepsis.suspected_infection AS
WITH abx_all AS (
    -- Prescrições dos antibióticos do catálogo na internação incluída, por qualquer via.
    -- Servem para a regra do "em uso": o mesmo princípio ativo conta qualquer que seja a via (§13).
    SELECT
        c.subject_id,
        c.hadm_id,
        ag.agent,                                   -- princípio ativo (sql/catalogs/abx_agents.csv)
        p.startdate::date AS start_day,
        -- Dias em uso: de STARTDATE a ENDDATE (§13). Sem ENDDATE, só o dia do início (§13);
        -- ENDDATE anterior a STARTDATE é tratado do mesmo jeito (decisão da autora, NOTAS_IMPLEMENTACAO.md).
        CASE
            WHEN p.enddate IS NULL OR p.enddate < p.startdate THEN p.startdate::date
            ELSE p.enddate::date
        END AS end_day,
        COALESCE(r.include, FALSE) AS systemic_route -- via oral/enteral ou parenteral (abx_routes.csv, A-31)
    FROM sepsis.cohort c
    JOIN mimiciii.prescriptions p ON p.hadm_id = c.hadm_id    -- ligação pela internação (§13)
    JOIN sepsis.abx_agents ag ON ag.drug = p.drug
    LEFT JOIN sepsis.abx_routes r ON r.route = COALESCE(p.route, '')
    WHERE p.drug_type IN ('MAIN', 'ADDITIVE')   -- mesmo filtro da montagem da lista do mimic-code
      AND p.startdate IS NOT NULL
),
abx_new AS (
    -- Antibiótico novo (A-32): prescrição por via sistêmica cujo princípio ativo não estava em uso
    -- em nenhum dos 2 dias de calendário anteriores ao início (CDC, 2018; RHEE et al., 2019).
    -- O horário é 00h00 da data de início, porque a tabela só registra a data (§10).
    SELECT DISTINCT
        a.subject_id,
        a.hadm_id,
        a.start_day::timestamp AS abx_time
    FROM abx_all a
    WHERE a.systemic_route
      AND NOT EXISTS (
          SELECT 1
          FROM abx_all prev
          WHERE prev.hadm_id = a.hadm_id
            AND prev.agent = a.agent
            AND prev.start_day <= a.start_day - 1   -- começou antes do dia do início...
            AND prev.end_day   >= a.start_day - 2   -- ...e estava em uso em algum dos 2 dias anteriores
      )
),
cultures AS (
    -- Coletas de cultura válidas (A-33, culture_specimens.csv) na internação incluída.
    -- Horário da coleta ou, sem ele, 00h00 da data (§10). Cada coleta conta uma vez por internação,
    -- horário e tipo de amostra (§13); para o pareamento basta o horário.
    SELECT DISTINCT
        c.subject_id,
        c.hadm_id,
        COALESCE(m.charttime, m.chartdate) AS culture_time
    FROM sepsis.cohort c
    JOIN mimiciii.microbiologyevents m ON m.hadm_id = c.hadm_id
    JOIN sepsis.culture_specimens s ON s.spec_type_desc = m.spec_type_desc
    WHERE s.include
      AND COALESCE(m.charttime, m.chartdate) IS NOT NULL
),
pairs AS (
    -- Infecção suspeita (SEYMOUR et al., 2016): antibiótico seguido de cultura em até 24 h,
    -- ou cultura seguida de antibiótico em até 72 h. Todos os pares que cumprem a regra entram.
    SELECT a.subject_id, a.hadm_id, a.abx_time, cu.culture_time
    FROM abx_new a
    JOIN cultures cu ON cu.hadm_id = a.hadm_id
    WHERE (cu.culture_time >= a.abx_time AND cu.culture_time <= a.abx_time + INTERVAL '24 hours')
       OR (cu.culture_time <  a.abx_time AND a.abx_time   <= cu.culture_time + INTERVAL '72 hours')
)
SELECT
    pr.subject_id,
    pr.hadm_id,
    LEAST(pr.abx_time, pr.culture_time) AS t_inf,   -- início do episódio: o primeiro dos dois eventos
    -- §10, passo 2: os dois eventos a partir do fim da janela (t0 + 48 h) e antes da alta ou do óbito.
    -- LEAST ignora DEATHTIME nulo, então o limite é a alta para quem não morreu na internação.
    BOOL_OR(
        pr.abx_time >= c.admittime + INTERVAL '48 hours'
        AND pr.culture_time >= c.admittime + INTERVAL '48 hours'
        AND pr.abx_time < LEAST(c.dischtime, c.deathtime)
        AND pr.culture_time < LEAST(c.dischtime, c.deathtime)
    ) AS is_considered,
    -- §11, critério 5: episódio que começa antes do fim da janela, inclusive antes de t0.
    LEAST(pr.abx_time, pr.culture_time) < c.admittime + INTERVAL '48 hours' AS starts_before_window
FROM pairs pr
JOIN sepsis.cohort c ON c.hadm_id = pr.hadm_id
GROUP BY pr.subject_id, pr.hadm_id, LEAST(pr.abx_time, pr.culture_time), c.admittime;

CREATE INDEX ON sepsis.suspected_infection (subject_id, t_inf);
