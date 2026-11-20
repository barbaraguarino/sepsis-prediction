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

## Descrição do Dataset

### Descrição dos dados

**Origem e versão.** MIMIC-III (*Medical Information Mart for Intensive Care III*), versão 1.4 (JOHNSON; POLLARD; MARK, 2016): dados desidentificados de pacientes internados em unidades de cuidados críticos do Beth Israel Deaconess Medical Center, em Boston (EUA), entre 2001 e 2012 (JOHNSON et al., 2016). A base reúne, nos mesmos pacientes, dados estruturados e notas clínicas em texto livre, que são as duas fontes comparadas no estudo. Foi instalada localmente no PostgreSQL, com os conceitos derivados do mimic-code (seção [Como reproduzir](#como-reproduzir)).

**Unidade e população.** A unidade de análise é o paciente, representado pela internação hospitalar que contém a sua primeira passagem pela UTI: uma linha, uma predição e uma contagem por paciente. O tempo zero ($t_0$) é a admissão hospitalar, e a predição é feita ao fim das primeiras 48 horas da internação ($t_0 + 48$ h).

**Critérios de inclusão e exclusão**, na ordem em que foram aplicados (Tabela 1).

*Tabela 1 — Fluxograma da coorte.*

| Etapa | Restam | Saem |
|---|---|---|
| Pacientes no MIMIC-III | 46.520 | — |
| 1. Inclusão: primeira passagem pela UTI | 46.476 | 44 |
| 2. Inclusão: idade ≥ 18 anos na admissão | 38.508 | 7.968 |
| 3. Inclusão: entrada na UTI até 48 h depois da admissão ($\Delta t \le 48$ h) | 33.183 | 5.325 |
| 4. Exclusão: óbito ou alta antes de $t_0 + 48$ h | 29.773 | 3.410 |
| 5. Exclusão: sepse iniciada antes do fim da janela de observação | 19.840 | 9.933 |

Fonte: elaboração própria; saída do caderno (seção 2.3.8).

**Desfecho.** O rótulo vale 1 quando o paciente desenvolve HOS depois da janela de observação, pelos critérios do Sepsis-3 (SINGER et al., 2016), operacionalizados com base em SEYMOUR et al. (2016): infecção suspeita (antibiótico novo combinado com a coleta de uma cultura, com até 24 h ou 72 h entre os dois, conforme a ordem) e aumento de pelo menos 2 pontos no SOFA, calculado hora a hora entre 48 h antes e 24 h depois do início da infecção. Na coorte final, 1.772 dos 19.840 pacientes têm HOS (8,93%).

**Atributos (entradas dos modelos)**, todos da janela de observação $[t_0, t_0 + 48\text{ h})$:

- **estruturados (15 variáveis, nos dois modelos):** idade, sexo e o pior valor da janela das variáveis dos seis componentes do SOFA (SINGER et al., 2016): PaO₂, FiO₂ e ventilação mecânica; plaquetas; bilirrubina; pressão arterial média e as doses de dopamina, dobutamina, epinefrina e norepinefrina; Escala de Coma de Glasgow; creatinina e débito urinário;
- **texto (só no modelo combinado):** as notas clínicas disponíveis na janela, salvo o resumo de alta, representadas por vetores de 768 dimensões do ClinicalBERT (ALSENTZER et al., 2019).

### Etapas de preparação dos dados ou pré-processamento

1. **Extração em SQL**, só de leitura, com os critérios 1 a 4; o resto é feito em pandas, nas células do caderno.
2. **Idade** em anos completos; as idades desidentificadas, acima de 89 anos, passam a valer 90 (JOHNSON et al., 2016).
3. **Rótulo e critério 5**: episódios de infecção suspeita, SOFA hora a hora e subida de 2 pontos, com as convenções do mimic-code.
4. **Variáveis estruturadas**: pior valor de cada uma na janela; valores impossíveis viram ausentes pelos limites dos scripts do mimic-code; valores ausentes ficam ausentes nos XGBoost, que os tratam de forma nativa.
5. **Notas**: as que ficaram disponíveis dentro da janela, sem as marcadas como erro; as sentenças com "sepsis" ou "septic" são removidas, para o texto não entregar o rótulo (WANG et al., 2022); as categorias de nota entram por cobertura de pelo menos 5% dos pacientes, calculada só no treino.
6. **Representação do texto**: cada nota é dividida em blocos de até 128 *tokens*; o vetor de cada bloco é o do *token* [CLS] da última camada do ClinicalBERT, usado só em inferência; a nota é a média dos seus blocos, e o paciente, a média das suas notas (AMROLLAHI et al., 2020).
7. **Divisão por paciente** em treino (80%) e teste (20%), estratificada pelo rótulo, com semente 42.
8. **Testes automáticos de vazamento**, em sete regras, rodando no caderno a cada execução.

### Link para a versão disponibilizada do dataset

MIMIC-III Clinical Database, versão 1.4, no PhysioNet: <https://doi.org/10.13026/C2XW26> (JOHNSON; POLLARD; MARK, 2016).

> **Acesso.** A base é de acesso restrito: exige credenciamento no PhysioNet e a assinatura do termo de uso, que proíbe compartilhar os dados e tentar identificar pacientes (PHYSIONET, 2026). **Nenhum dado do MIMIC-III está neste repositório**: nem tabelas, nem notas, nem predições por paciente; as saídas gravadas do caderno mostram só agregados.

### Limitações e possíveis vieses

- Um único hospital, de 2001 a 2012, só com validação interna: o desempenho pode não se manter em outro hospital, período ou prática de registro.
- O critério 4 tende a excluir os pacientes que pioram e morrem cedo (viés de seleção).
- A prevalência de HOS (8,93%) fica acima da referência de cerca de 5,7% (MARKWART et al., 2020), o que é compatível com um rótulo mais amplo que a sepse clínica, mas também com população e definição diferentes.
- Componente do SOFA sem medida vale 0 ponto, o que pode ter inflado o critério 5 e o rótulo.
- O ClinicalBERT foi pré-treinado com as notas do próprio MIMIC-III, inclusive as dos pacientes do teste, sem os rótulos (ALSENTZER et al., 2019).

## Modelo de aprendizado de máquina

### Formalização matemática

**Tarefa.** Classificação binária, com uma predição por paciente no instante $t_0 + 48$ h. Para cada paciente $i$ da coorte:

- $y_i \in \{0, 1\}$ é o rótulo: 1 se o paciente desenvolve HOS depois da janela de observação, 0 caso contrário;
- $\mathbf{x}_i \in \mathbb{R}^{15}$ é o vetor das 15 variáveis estruturadas da janela (uma componente pode ficar ausente);
- $\mathbf{z}_i \in \mathbb{R}^{768}$ é a representação das notas do paciente, definida abaixo.

**Representação do texto.** Seja $N_i$ o conjunto das notas do paciente $i$ na janela, nas categorias escolhidas, e $B_n$ o conjunto dos blocos de até 128 *tokens* da nota $n$. Com $\mathbf{h}(b) \in \mathbb{R}^{768}$, o vetor do *token* [CLS] na última camada do ClinicalBERT para o bloco $b$:

$$\mathbf{z}_i = \frac{1}{|N_i|} \sum_{n \in N_i} \left( \frac{1}{|B_n|} \sum_{b \in B_n} \mathbf{h}(b) \right)$$

Em palavras: o vetor de cada nota é a média dos vetores dos seus blocos, e o do paciente é a média dos vetores das suas notas, de modo que toda nota pesa igual, seja curta ou longa. $|N_i|$ e $|B_n|$ são as quantidades de notas e de blocos. Sem nenhuma nota, as 768 componentes de $\mathbf{z}_i$ ficam ausentes.

**Os dois modelos comparados.** Os dois usam o mesmo algoritmo, o XGBoost, que soma as saídas de $K$ árvores de decisão, cada uma corrigindo o erro das anteriores:

$$\hat{p}_i = \sigma\!\left( \sum_{k=1}^{K} f_k(\mathbf{u}_i) \right), \qquad \sigma(s) = \frac{1}{1 + e^{-s}}$$

em que $\hat{p}_i$ é a probabilidade estimada de HOS, $f_k$ é a $k$-ésima árvore, $K$ é o número de árvores (`n_estimators`) e $\sigma$ é a função logística, que leva a soma das árvores para o intervalo de 0 a 1. A entrada $\mathbf{u}_i$ é o que distingue os dois tratamentos:

- **modelo só estruturado:** $\mathbf{u}_i = \mathbf{x}_i$ (15 entradas);
- **modelo combinado:** $\mathbf{u}_i = [\mathbf{x}_i; \mathbf{z}_i]$, a concatenação das duas listas (15 + 768 = 783 entradas) (QIN et al., 2021).

As árvores são ajustadas minimizando a entropia cruzada binária no treino, que pune mais quanto mais confiante e errada for a probabilidade:

$$\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log \hat{p}_i + (1 - y_i) \log (1 - \hat{p}_i) \right]$$

com $n$ o número de pacientes do treino.

**Decisão no limiar.** O paciente é classificado como positivo quando $\hat{p}_i \ge \tau$. O limiar $\tau$ de cada modelo é escolhido nas predições fora da dobra do treino: entre os valores com sensibilidade de pelo menos 0,80, o de maior F1; em empate, o maior.

**Hipótese da QP1.** Com $\delta = AUPRC_{comb} - AUPRC_{est}$, a diferença de AUPRC entre o modelo combinado e o só estruturado nos mesmos pacientes do teste:

- $H_0$: $\delta = 0$ (as notas não mudam a AUPRC);
- $H_1$: $\delta \ne 0$ (bicaudal, $\alpha = 0{,}05$).

$H_0$ é rejeitada quando o intervalo de confiança de 95% de $\delta$ não contém o zero.

**Algoritmo e justificativa.** O XGBoost é o mesmo nos dois tratamentos, para que a diferença de desempenho reflita só a presença das notas; trata valores ausentes de forma nativa e foi usado nos estudos que combinam texto e dados estruturados na predição de sepse (QIN et al., 2021). O ClinicalBERT foi pré-treinado com notas clínicas do próprio MIMIC-III (ALSENTZER et al., 2019) e roda localmente, sem enviar texto a serviços externos. Nenhuma técnica de rebalanceamento de classes é usada: o desbalanceamento é tratado pela AUPRC, pela estratificação e pelo limiar, e rebalancear exigiria recalibrar as probabilidades (COLLINS et al., 2024).

**Referências de comparação (descritivas, fora do teste de hipótese).**

- **Regressão logística** com regularização L2, só com as 15 variáveis estruturadas, com imputação pela mediana e padronização ajustadas só nas dobras de treino.
- **qSOFA**, escore clínico sem treino: 1 ponto para cada critério (frequência respiratória ≥ 22/min, pressão sistólica ≤ 100 mmHg, Glasgow ≤ 13), com corte de 2 ou mais pontos (SEYMOUR et al., 2016).

**Modelo exploratório com ajuste fino.** Um terceiro XGBoost combinado usa o ClinicalBERT ajustado à tarefa com os rótulos do treino, em vez de só em inferência; cada paciente do treino recebe a representação de um ajuste feito sem ele. Há duas variantes: A, como fixada no plano, e B1, que usa como entrada o escore de HOS do texto por paciente, como no FBERT de QIN et al. (2021). É descritivo, avaliado no teste uma única vez, e não muda nenhum resultado dos modelos principais. Resultados: [a preencher depois do teste único de 23/11/2026].

### Método de validação

- **Divisão única** em treino (80%) e teste (20%), por paciente e estratificada pelo rótulo (semente 42); nenhum paciente aparece nos dois conjuntos.
- **Validação cruzada estratificada de 5 dobras** dentro do treino, as mesmas para todos os modelos, para a busca de hiperparâmetros e a escolha do limiar. Toda etapa que aprende com os dados (imputação, padronização, escolha das categorias de nota) é ajustada só nas dobras de treino de cada rodada.
- **Retreino** de cada modelo no treino inteiro, com os hiperparâmetros e o limiar escolhidos.
- **Teste usado uma única vez**, na avaliação final, com os modelos congelados antes; nenhuma decisão de modelagem usa o teste.
- **Design pareado:** os dois tratamentos são avaliados nos mesmos pacientes do teste, e o intervalo de $\delta$ vem de um *bootstrap* pareado e estratificado pelo rótulo, que sorteia pacientes com reposição, B = 10.000 vezes (semente 42), e usa os percentis 2,5% e 97,5%.

### Hiperparâmetros

Busca aleatória de 50 combinações, sorteadas com a semente 42 e as mesmas nos dois XGBoost; vence a de maior AUPRC média nas 5 dobras. Objetivo `binary:logistic` (entropia cruzada binária) e `tree_method="hist"`; os demais ficam no padrão da biblioteca.

| Hiperparâmetro | Faixa |
|---|---|
| `max_depth` (profundidade máxima da árvore) | inteiro de 3 a 8 |
| `min_child_weight` (peso mínimo por folha) | 1 a 10 |
| `gamma` (redução mínima da perda para dividir um nó) | 0 a 5 |
| `learning_rate` (taxa de aprendizado) | 0,01 a 0,3, em escala logarítmica |
| `n_estimators` (número de árvores, $K$) | inteiro de 100 a 1.000 |
| `subsample` (fração de pacientes por árvore) | 0,6 a 1,0 |
| `colsample_bytree` (fração de variáveis por árvore) | 0,3 a 1,0 |

Na regressão logística, `C` (o inverso da força da regularização) foi escolhido entre 10⁻⁴ e 10², em potências de 10. Escolhidas: combinação 37 no XGBoost só estruturado, combinação 5 no combinado e `C` = 0,01 na regressão logística; os valores de cada combinação estão na seção 2.4 do caderno.

### Medidas de desempenho

- **Principal:** AUPRC, a área sob a curva de precisão–revocação, calculada como precisão média (`average_precision_score`). Com a HOS em cerca de 9% dos pacientes, a AUPRC mostra melhor que a AUROC o desempenho na classe rara; um modelo que sorteia ao acaso tem AUPRC próxima da prevalência.
- **Secundárias:** AUROC, a área sob a curva ROC; no limiar, sensibilidade, especificidade, precisão (valor preditivo positivo, VPP), F1 e acurácia, mais a matriz de confusão; calibração pelo *Brier Score* e pela curva de calibração suavizada (LOWESS).
- Todas no conjunto de teste, com intervalo de confiança de 95% do mesmo *bootstrap* pareado.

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
