# sepsis-prediction

Predição de sepse de início hospitalar no MIMIC-III: XGBoost só com dados estruturados × XGBoost com dados estruturados e notas clínicas.

## Conceitos do mimic-code (`mimiciii_derived`)

O estudo usa os conceitos derivados do mimic-code, construídos no schema `mimiciii_derived` do PostgreSQL (decisão D8). Os scripts não são copiados para este repositório; fica registrado só o commit usado.

- **Origem:** https://github.com/MIT-LCP/mimic-code (licença MIT)
- **Commit:** `303d26c623dcc9c49cc0f204468d4acc2f063797` (01/09/2026)
- **Pasta usada:** `mimic-iii/concepts_postgres/`, mais `mimic-iii/concepts/diagnosis/ccs_multi_dx.csv.gz`, lido pelo script `diagnosis/ccs_multi_dx.sql`
- **Alterações:** nenhuma

Para reproduzir, a partir da raiz deste repositório (a pasta `sql/mimic-code/` é ignorada pelo Git):

```bash
git clone https://github.com/MIT-LCP/mimic-code.git sql/mimic-code
git -C sql/mimic-code checkout 303d26c623dcc9c49cc0f204468d4acc2f063797
psql -d mimic -c "CREATE SCHEMA IF NOT EXISTS mimiciii_derived;"
cd sql/mimic-code/mimic-iii/concepts_postgres
psql -d mimic -X -v ON_ERROR_STOP=1 -f postgres-make-concepts.sql
```

Os scripts só leem o schema `mimiciii` (os dados do MIMIC-III v1.4) e gravam em `mimiciii_derived`. A seção 3.1 do notebook confere se a construção está completa.

### Registro de construção

- **29/10/2026**: execução completa, das 12:34 às 13:49 (75 min), sem erros. As 85 tabelas do script existem em `mimiciii_derived` e nenhuma está vazia. Passos mais lentos: `pivoted_fio2` (36 min), `pivoted_oasis` (10 min), `pivoted_sofa` (7,5 min) e `pivoted_vital` (6,7 min).
- Uma execução anterior (26/10/2026) foi interrompida em `pivoted_fio2`, sem erro, com 31 tabelas criadas; a de 29/10 recriou todas desde o início.
