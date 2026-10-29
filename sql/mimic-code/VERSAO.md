# Scripts do mimic-code

Origem: https://github.com/MIT-LCP/mimic-code (licença MIT, ver `LICENSE`).

- **Commit**: `303d26c623dcc9c49cc0f204468d4acc2f063797` (01/09/2026; tag v3.0.1 + 242 commits)
- **Pasta de origem**: `mimic-iii/concepts_postgres/` (mais `mimic-iii/concepts/diagnosis/ccs_multi_dx.csv.gz`, lido pelo script `diagnosis/ccs_multi_dx.sql`)
- **Alterações**: nenhuma; os arquivos são cópias fiéis.
- **Destino**: schema `mimiciii_derived` (decisão D8). Os scripts só leem o schema `mimiciii`.

Execução (a partir desta pasta, sem caminhos absolutos). O banco local se chama `mimic` e é indicado pela variável `PGDATABASE`, sem usuário nem senha no comando (acesso pelo usuário do sistema):

```bash
export PGDATABASE=mimic
psql -c "CREATE SCHEMA IF NOT EXISTS mimiciii_derived;"
cd mimic-iii/concepts_postgres
psql -X -v ON_ERROR_STOP=1 -c '\timing on' -f postgres-make-concepts.sql
```

## Registro de construção

- **29/10/2026**: execução completa, das 12:34 às 13:49 (75 min), sem erros. As 85 tabelas do script existem em `mimiciii_derived` e nenhuma está vazia. Passos mais lentos: `pivoted_fio2` (36 min), `pivoted_oasis` (10 min), `pivoted_sofa` (7,5 min) e `pivoted_vital` (6,7 min).
- Uma execução anterior (26/10/2026) foi interrompida em `pivoted_fio2`, sem erro, com 31 tabelas criadas; a de 29/10 recriou todas desde o início.
