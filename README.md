# sepsis-prediction

Predição de sepse de início hospitalar no MIMIC-III: XGBoost só com dados estruturados × XGBoost com dados estruturados e notas clínicas.

> **Rascunho (tarefa 7.2, 20/11/2026).** Os números do modelo com ajuste fino entram depois do teste único de 23/11/2026. O caderno do estudo é [`notebooks/estudo.ipynb`](notebooks/estudo.ipynb).

## Motivação/Objetivo

**Problema.** A sepse é uma disfunção orgânica com risco de vida causada por uma resposta desregulada do organismo a uma infecção; na prática, é reconhecida quando um paciente com infecção suspeita tem um aumento agudo de pelo menos 2 pontos no escore SOFA (*Sequential Organ Failure Assessment*), que soma a disfunção de seis sistemas do corpo (SINGER et al., 2016). Este estudo trata da **sepse de início hospitalar** (*hospital-onset sepsis*, HOS), que se desenvolve mais de 48 horas depois da admissão no hospital, diferente da sepse que o paciente já traz ao chegar (GINESTRA et al., 2024).

**Relevância para a saúde.** Os pacientes com HOS têm desfechos piores que os com sepse comunitária: mais ventilação mecânica, mais internação em Unidade de Terapia Intensiva (UTI), internações mais longas e maior mortalidade (GINESTRA et al., 2024), além de maior custo hospitalar (PAGE; DONNELLY; WANG, 2015). O reconhecimento é difícil, porque o paciente já internado costuma ter alterações causadas pela doença que motivou a internação, o que confunde sinais novos com antigos e atrasa o tratamento (GINESTRA et al., 2024).

**Lacuna.** O prontuário eletrônico reúne dados estruturados (sinais vitais, exames) e notas clínicas em texto livre (YAN; GUSTAD; NYTRØ, 2022). A maioria dos modelos de predição de sepse usa só os dados estruturados (AMROLLAHI et al., 2020), embora haja evidência de que as notas trazem informação complementar (AMROLLAHI et al., 2020; YAN; GUSTAD; NYTRØ, 2022). Nos trabalhos revisados, esse ganho não foi avaliado para a HOS como entidade distinta, com o tempo contado a partir da admissão hospitalar, nem foram examinados os casos em que o texto muda a predição.

**Objetivo.** Avaliar o valor incremental da informação extraída de notas clínicas, em relação aos dados estruturados, para a predição de HOS em pacientes adultos de UTI, comparando um modelo só com dados estruturados e um modelo combinado (dados estruturados + notas), e caracterizar os casos em que o texto altera a predição.

**Definição GQM** (*Goal-Question-Metric*). Analisar dois modelos preditivos de HOS (só com dados estruturados e combinado), com o propósito de avaliar o valor incremental agregado pelas notas clínicas, em relação ao desempenho preditivo, medido pela área sob a curva de precisão–revocação (AUPRC), e à mudança de predição caso a caso, do ponto de vista do pesquisador em aprendizado de máquina aplicado à saúde, no contexto de pacientes adultos cuja primeira passagem pela UTI começa até 48 horas depois da admissão hospitalar, sem sepse iniciada nessas 48 horas, na base MIMIC-III.

**Perguntas de pesquisa.**

- **QP1 (confirmatória):** em pacientes adultos de UTI sem sepse iniciada na janela de observação, qual é o valor incremental da informação extraída das notas clínicas, em relação aos dados estruturados, para a predição de HOS? Tem hipótese formal, testada pela diferença de AUPRC no conjunto de teste.
- **QP2 (exploratória):** em quais casos específicos essa informação textual altera a predição do modelo? Não tem hipótese; é respondida pela inspeção, por regras, dos pacientes em que os dois modelos discordam.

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
