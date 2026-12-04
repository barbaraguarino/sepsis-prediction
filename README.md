# Sepsis Prediction

![Python 3.14.4](figuras/selos/python.svg) ![Jupyter](figuras/selos/jupyter.svg) ![PostgreSQL 18.6](figuras/selos/postgresql.svg) ![XGBoost](figuras/selos/xgboost.svg) ![ClinicalBERT](figuras/selos/clinicalbert.svg) ![PyTorch](figuras/selos/pytorch.svg) ![MIMIC-III 1.4](figuras/selos/mimic.svg) [![Licença MIT](figuras/selos/licenca.svg)](LICENSE)

## Introdução

Este estudo pergunta se o texto que a equipe de saúde escreve no prontuário ajuda a prever a sepse que começa durante a internação. Para isso, compara dois modelos XGBoost, um algoritmo de aprendizado de máquina feito de muitas árvores de decisão. Um usa só dados estruturados, como sinais vitais e exames. O outro usa esses dados e também as notas clínicas. Todo o estudo está no caderno [`notebooks/estudo.ipynb`](notebooks/estudo.ipynb), e este texto indica a seção do caderno de cada resultado.

A sepse é uma reação grave do corpo a uma infecção, que faz falhar órgãos como o pulmão, o rim ou o fígado. Pelo consenso Sepsis-3, ela é reconhecida quando um paciente com infecção suspeita sobe pelo menos 2 pontos no escore SOFA (*Sequential Organ Failure Assessment*), que mede a falha de seis sistemas do corpo (SINGER et al., 2016).

A sepse de início hospitalar (*hospital-onset sepsis*, HOS) começa mais de 48 horas depois da admissão no hospital. A sepse comunitária, ao contrário, já está presente quando o paciente chega (GINESTRA et al., 2024).

## Motivação

A sepse mata. Mesmo uma falha pequena de órgão no momento da suspeita de infecção já se associa a mortalidade hospitalar acima de 10% (SINGER et al., 2016).

A HOS é mais grave que a sepse comunitária. Os pacientes com HOS têm duas vezes mais chance de precisar de ventilação mecânica e de Unidade de Terapia Intensiva (UTI), ficam internados mais que o dobro do tempo e têm duas vezes mais chance de morrer (GINESTRA et al., 2024). O custo hospitalar também é maior (PAGE; DONNELLY; WANG, 2015). Na UTI, 48,7% dos casos de sepse com disfunção orgânica começam no hospital (intervalo de confiança de 95%, IC 95%: 38,3–59,3%), e a mortalidade desse grupo é de cerca de 52,3% (IC 95%: 43,4–61,1%) (MARKWART et al., 2020).

A HOS também é mais difícil de reconhecer. Os sinais novos se confundem com os da doença que levou à internação, e o tratamento atrasa (GINESTRA et al., 2024).

O prontuário eletrônico guarda dados estruturados e notas clínicas em texto livre (YAN; GUSTAD; NYTRØ, 2022). A maioria dos modelos de predição de sepse usa só os dados estruturados, embora as notas tragam informação a mais (AMROLLAHI et al., 2020; YAN; GUSTAD; NYTRØ, 2022). Nos trabalhos revisados, esse ganho não foi medido para a HOS, com o tempo contado da admissão no hospital, nem foram examinados os casos em que o texto muda a predição.

## Objetivo

O objetivo é medir quanto as notas clínicas acrescentam aos dados estruturados na predição de HOS em adultos de UTI, e entender em quais casos o texto muda a predição.

Na formulação GQM (*Goal-Question-Metric*):

- objeto: os dois modelos, só com dados estruturados e combinado;
- ponto de vista: o do pesquisador em aprendizado de máquina aplicado à saúde;
- contexto: adultos cuja primeira passagem pela UTI começa até 48 horas depois da admissão, sem sepse nessas 48 horas, no MIMIC-III.

São duas perguntas de pesquisa:

- QP1, confirmatória: qual é o valor incremental das notas clínicas, em relação aos dados estruturados, para prever HOS? Ela tem hipótese formal, testada no conjunto de teste;
- QP2, exploratória: em quais casos o texto muda a predição do modelo? Ela não tem hipótese.

A AUPRC, a medida principal, está explicada em [Medidas de desempenho](#medidas-de-desempenho).

## Descrição do Dataset

### Descrição dos dados

Os dados vêm do [MIMIC-III](https://physionet.org/content/mimiciii/1.4/) (*Medical Information Mart for Intensive Care III*), versão 1.4 (JOHNSON; POLLARD; MARK, 2016b), distribuído pelo PhysioNet. São dados desidentificados de pacientes de UTI do Beth Israel Deaconess Medical Center, em Boston (EUA), de 2001 a 2012 (JOHNSON et al., 2016a), com dados estruturados e notas clínicas dos mesmos pacientes.

Cada paciente entra uma vez, pela internação em que passou pela UTI pela primeira vez. O relógio começa na admissão no hospital, o tempo zero ($t_0$). Os modelos olham só as primeiras 48 horas, a janela de observação, e fazem uma única predição no fim dela, em $t_0 + 48$ h.

A Figura 1 mostra quem entrou no estudo. Dos 46.520 pacientes da base, ficaram 19.840. O critério 3 usa o $\Delta t$, o tempo entre a admissão no hospital e a entrada na UTI.

![Fluxograma da coorte](figuras/fluxograma.png)

Figura 1 — Fluxograma da coorte. As caixas azuis mostram quantos pacientes restam, e as cinza, quantos saem em cada critério. Fonte: elaboração própria; saída do caderno (seção 2.3.8).

O rótulo diz se o paciente teve HOS depois da janela, pelos critérios do Sepsis-3 (SINGER et al., 2016), aplicados como em SEYMOUR et al. (2016). Primeiro vem a infecção suspeita, um antibiótico novo e uma cultura, o exame que procura o microrganismo, com a cultura até 24 h depois do antibiótico ou o antibiótico até 72 h depois da cultura. Depois vem a subida de pelo menos 2 pontos no SOFA, entre 48 h antes e 24 h depois da infecção. Na coorte final, 1.772 dos 19.840 pacientes tiveram HOS (8,93%). O tempo até a HOS varia de paciente para paciente, como mostra a Figura 2.

![Horizonte de predição](figuras/horizonte.png)

Figura 2 — Horizonte de predição, o tempo entre o fim da janela e o início da HOS, em faixas de 24 h, nos pacientes com HOS da coorte e do teste. Barras à esquerda são casos que começaram mais cedo. Fonte: elaboração própria; saída do caderno (seção 3.2.3).

Os dois modelos recebem as mesmas 15 variáveis estruturadas, e só o combinado recebe o texto, como mostra a Tabela 1. O texto passa pelo ClinicalBERT, um modelo de linguagem treinado com notas clínicas, que transforma cada trecho em 768 números (ALSENTZER et al., 2019).

Tabela 1 — Entradas dos modelos, agrupadas pelos seis componentes do SOFA (SINGER et al., 2016). Das variáveis clínicas, entra o pior valor na janela de observação.

| Grupo | Entrada | Só estruturado | Combinado |
|---|---|:---:|:---:|
| Demografia | Idade e sexo | ✓ | ✓ |
| Respiratório | PaO₂, FiO₂ e ventilação mecânica | ✓ | ✓ |
| Coagulação | Plaquetas | ✓ | ✓ |
| Fígado | Bilirrubina | ✓ | ✓ |
| Cardiovascular | Pressão arterial média e doses de dopamina, dobutamina, epinefrina e norepinefrina | ✓ | ✓ |
| Sistema nervoso | Escala de Coma de Glasgow | ✓ | ✓ |
| Renal | Creatinina e débito urinário | ✓ | ✓ |
| Texto | Notas clínicas da janela, salvo o resumo de alta, pelo ClinicalBERT (ALSENTZER et al., 2019) | — | ✓ |
| **Total** | | **15** | **15 + 768 = 783** |

Fonte: elaboração própria.

### Etapas de preparação dos dados ou pré-processamento

A extração foi feita em SQL, só de leitura, e o resto em pandas, nas células do caderno. A Tabela 2 resume cada etapa e onde ela está no caderno.

Tabela 2 — Etapas de preparação dos dados.

| Etapa | O que foi feito | Seção do caderno |
|---|---|---|
| Seleção | Critérios 1 a 4 da Figura 1 | 2.3.2 |
| Idade | Em anos completos. Acima de 89 anos, a base esconde a idade, que passou a valer 90 (JOHNSON et al., 2016a) | 2.3.3 |
| Rótulo e critério 5 | Infecção suspeita e subida do SOFA hora a hora, com as regras do mimic-code | 2.3.5 a 2.3.7 |
| Variáveis | Pior valor de cada variável na janela. Valores impossíveis viraram ausentes, e o XGBoost lida com ausentes | 2.3.9 |
| Divisão | 80% treino e 20% teste, com a mesma proporção de HOS nos dois e semente 42 | 2.3.10 |
| Notas | Só as escritas dentro da janela, nos tipos de nota presentes em pelo menos 5% dos pacientes do treino | 2.3.12 |
| Texto | Frases com "sepsis" ou "septic" removidas, para não entregar a resposta (WANG et al., 2022). Notas cortadas em blocos de até 128 *tokens*, os pedaços de palavra que o modelo lê | 2.3.13 |
| Representação | Cada bloco vira 768 números no ClinicalBERT, sem treiná-lo de novo. As médias por nota e por paciente, como em AMROLLAHI et al. (2020), estão na [Formalização matemática](#formalização-matemática) | 2.3.15 |

Fonte: elaboração própria.

A cada execução, testes automáticos conferem sete regras contra vazamento, e todas passaram, isto é, contra o modelo receber informação que entrega a resposta ou que ainda não existiria no momento da predição (seção 2.2.13).

### Link para a versão disponibilizada do dataset

O [MIMIC-III Clinical Database, versão 1.4](https://doi.org/10.13026/C2XW26) (JOHNSON; POLLARD; MARK, 2016b) está no PhysioNet (POLLARD et al., 2026). O acesso exige credenciamento e a assinatura do [termo de uso](https://physionet.org/content/mimiciii/view-dua/1.4/), que proíbe repassar os dados e tentar identificar pacientes (PHYSIONET, 2026). Por isso, nenhum dado do MIMIC-III está neste repositório, e o caderno mostra só agregados.

### Limitações e possíveis vieses

- O critério 4 tira quem morreu ou teve alta antes de 48 h. Isso exclui os pacientes que pioram muito cedo, um viés de seleção.
- A HOS apareceu em 8,93% da coorte, acima da referência de cerca de 5,7% (MARKWART et al., 2020). O rótulo pode ser mais amplo que a sepse clínica, ou a população e a definição podem ser outras.
- No SOFA, um componente sem medida vale 0, o que pode inflar o rótulo e o critério 5 da Figura 1, que exclui quem teve sepse antes do fim da janela.

O hospital único e o pré-treino do ClinicalBERT estão em [Ameaças à validade e limitações](#ameaças-à-validade-e-limitações).

## Modelo de aprendizado de máquina

### Formalização matemática

Para cada paciente $i$:

- $y_i$ vale 1 se ele teve HOS depois da janela e 0 se não;
- $\mathbf{x}_i \in \mathbb{R}^{15}$ são as 15 variáveis estruturadas da Tabela 1;
- $\mathbf{z}_i \in \mathbb{R}^{768}$ são os 768 números do texto.

O vetor do texto é a média das notas, e cada nota é a média dos seus blocos:

$$\mathbf{z}_i = \frac{1}{|N_i|} \sum_{n \in N_i} \left( \frac{1}{|B_n|} \sum_{b \in B_n} \mathbf{h}(b) \right)$$

em que $N_i$ são as notas do paciente, $B_n$ são os blocos da nota $n$ e $\mathbf{h}(b)$ são os 768 números do bloco $b$. Assim, nota curta e nota longa pesam igual. Sem nenhuma nota, $\mathbf{z}_i$ fica ausente.

O XGBoost soma $K$ árvores, e a função logística $\sigma$ transforma a soma numa probabilidade de HOS entre 0 e 1:

$$\hat{p}_i = \sigma\!\left( \sum_{k=1}^{K} f_k(\mathbf{u}_i) \right), \qquad \sigma(s) = \frac{1}{1 + e^{-s}}$$

O modelo só estruturado usa $\mathbf{u}_i = \mathbf{x}_i$. O combinado junta os dois vetores, $\mathbf{u}_i = [\mathbf{x}_i; \mathbf{z}_i]$ (QIN et al., 2021). As árvores são treinadas para reduzir a entropia cruzada binária, um erro que cresce quando o modelo erra com muita confiança:

$$\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log \hat{p}_i + (1 - y_i) \log (1 - \hat{p}_i) \right]$$

O paciente recebe alerta quando $\hat{p}_i \ge \tau$. O limiar $\tau$ é escolhido no treino. Entre os limiares com sensibilidade de pelo menos 0,80, vence o de maior F1 e, em empate, o maior.

A QP1 é testada pela diferença de AUPRC entre os dois modelos, $\delta = AUPRC_{comb} - AUPRC_{est}$:

- $H_0$: $\delta = 0$, as notas não mudam a AUPRC;
- $H_1$: $\delta \ne 0$ (bicaudal, $\alpha = 0{,}05$).

$H_0$ é rejeitada se o IC 95% de $\delta$ não incluir o zero.

### Algoritmo e modelos de comparação

Os dois modelos da QP1 usam o mesmo XGBoost, para que a única diferença entre eles seja o texto. O XGBoost lida com valores ausentes sem preparo extra e foi usado por QIN et al. (2021) para juntar texto e dados estruturados. O ClinicalBERT foi treinado com notas do próprio MIMIC-III (ALSENTZER et al., 2019) e roda no computador, sem mandar texto para fora. Os casos de HOS não foram repetidos para equilibrar as classes, porque isso distorceria as probabilidades previstas (COLLINS et al., 2024).

A Tabela 3 mostra todos os modelos avaliados. Só os dois primeiros respondem à QP1.

Tabela 3 — Modelos avaliados.

| Papel | Modelo | Entrada | Para que serve | Seção do caderno |
|---|---|---|---|---|
| QP1 | XGBoost só estruturado | 15 variáveis | Base da comparação | 3.1.1 a 3.2.2 |
| QP1 | XGBoost combinado | 15 variáveis e 768 números do texto, 783 entradas | Mede o ganho das notas | 3.1.1 a 3.2.2 |
| Referência | Regressão logística com regularização L2 | 15 variáveis | Compara com um modelo mais simples | 3.1.1 a 3.2.2 |
| Referência | qSOFA | Frequência respiratória ≥ 22/min, pressão sistólica ≤ 100 mmHg e Glasgow ≤ 13, 1 ponto cada, alerta com 2 ou mais (SEYMOUR et al., 2016) | Compara com um escore de beira de leito, sem treino | 3.2.2 |
| Descritivo | Combinado com mascaramento | Notas sem os nomes de antibiótico e cultura, que fazem parte do rótulo | Verifica se o ganho vem só dessas palavras | 3.2.1 |
| Exploratório | Ajuste fino, variante A | 15 variáveis e o texto pelo ClinicalBERT ajustado à tarefa | Verifica se adaptar o ClinicalBERT ajuda | 3.3.9 a 3.3.11 |
| Exploratório | Ajuste fino, variante B1 | 15 variáveis e o texto resumido num único escore de risco, como no FBERTM de QIN et al. (2021) | Verifica se o texto ajuda como um único número | 3.3.13 |

Fonte: elaboração própria.

O ajuste fino treina de novo o ClinicalBERT com os rótulos do treino. Para não haver vazamento, cada paciente do treino recebe os números de um ajuste feito sem ele.

### Método de validação

Os pacientes foram divididos uma única vez, 80% para treino e 20% para teste, e ninguém aparece nos dois. Dentro do treino, uma validação cruzada de 5 dobras escolheu os hiperparâmetros e o limiar, como mostra a Figura 3, em [Avaliação](#amostras-usadas-para-treinamento-validação-e-teste). Tudo o que aprende com os dados foi ajustado só no treino de cada rodada. No fim, cada modelo foi treinado de novo com todo o treino, congelado e avaliado no teste uma única vez.

O IC 95% vem de um *bootstrap*. Os pacientes do teste são sorteados de novo, com reposição, 10.000 vezes (semente 42), e $\delta$ é recalculado em cada sorteio. O intervalo vai do percentil 2,5% ao 97,5%. Os dois modelos usam os mesmos sorteios, o que torna a comparação pareada.

### Hiperparâmetros

Hiperparâmetros são escolhas de configuração que o modelo não aprende sozinho, como a profundidade das árvores. Foram testadas 50 combinações sorteadas (semente 42), as mesmas nos dois XGBoost, e venceu a de maior AUPRC média nas 5 dobras, sem uso do teste. O objetivo do XGBoost foi `binary:logistic`, com `tree_method="hist"`, e o resto ficou no padrão da biblioteca. A Tabela 4 mostra o que foi buscado.

Tabela 4 — Hiperparâmetros buscados, o que cada um controla e a faixa da busca.

| Modelo | Hiperparâmetro | O que controla | Faixa da busca |
|---|---|---|---|
| XGBoost | `max_depth` | Profundidade máxima de cada árvore. Árvores mais fundas captam combinações entre variáveis, mas se ajustam mais ao treino | inteiro de 3 a 8 |
| XGBoost | `min_child_weight` | Peso mínimo de pacientes numa folha. Valores maiores deixam a árvore mais conservadora | 1 a 10 |
| XGBoost | `gamma` | Redução mínima da perda para dividir um nó. Valores maiores evitam divisões que quase não ajudam | 0 a 5 |
| XGBoost | `learning_rate` | Taxa de aprendizado, o quanto cada árvore nova corrige as anteriores | 0,01 a 0,3, em escala logarítmica |
| XGBoost | `n_estimators` | Número de árvores, o $K$ da fórmula | inteiro de 100 a 1.000 |
| XGBoost | `subsample` | Fração dos pacientes sorteada para construir cada árvore | 0,6 a 1,0 |
| XGBoost | `colsample_bytree` | Fração das entradas sorteada para construir cada árvore | 0,3 a 1,0 |
| Regressão logística | `C` | Inverso da força da regularização L2. Valores menores deixam o modelo mais simples | 10⁻⁴ a 10², em potências de 10 |

Fonte: elaboração própria; caderno (seção 2.4).

Venceram a combinação 37 no XGBoost só estruturado, a 5 no combinado e `C` = 0,01 na regressão logística. Os valores estão na seção 2.4 do caderno, e a escolha, na seção 3.1.1.

### Medidas de desempenho

A medida principal é a AUPRC. Ela resume, em todos os limiares, quantos alertas acertam, a precisão, e quantos pacientes com HOS são encontrados, a revocação, que é o mesmo que sensibilidade. Com a HOS em cerca de 9% dos pacientes, ela mostra melhor que a AUROC o desempenho nos casos raros. Um modelo que sorteia ao acaso tem AUPRC próxima da prevalência. A Tabela 5 explica todas as medidas.

Tabela 5 — Medidas de desempenho e o que cada uma mostra.

| Medida | O que mostra | Papel |
|---|---|---|
| AUPRC | Área sob a curva que cruza, em todos os limiares, a precisão e a revocação | Principal |
| AUROC | Área sob a curva ROC, que cruza a sensibilidade e a taxa de falsos positivos em todos os limiares | Secundária |
| Sensibilidade, ou revocação | Fração dos pacientes com HOS que recebem alerta | Secundária, no limiar |
| Especificidade | Fração dos pacientes sem HOS que não recebem alerta | Secundária, no limiar |
| Precisão, ou valor preditivo positivo (VPP) | Fração dos alertas que acertam | Secundária, no limiar |
| F1 | Média harmônica da precisão e da sensibilidade | Secundária, no limiar |
| Acurácia | Fração de acertos entre todos os pacientes, alta mesmo com poucos acertos na classe rara | Secundária, no limiar |
| Matriz de confusão | Contagem de verdadeiros positivos (VP), falsos positivos (FP), falsos negativos (FN) e verdadeiros negativos (VN) | Secundária, no limiar |
| *Brier Score* | Erro quadrático médio da probabilidade prevista, menor quando o risco previsto bate com o observado | Calibração |
| Curva de calibração | Risco previsto contra o observado, suavizada pelo LOWESS, uma média local que alisa a curva | Calibração |

Fonte: elaboração própria.

Todas as medidas foram calculadas no conjunto de teste, com IC 95% do *bootstrap*.

## Avaliação

### Amostras usadas para treinamento, validação e teste

A Figura 3 mostra a divisão dos 19.840 pacientes (seção 2.3.10), e a Tabela 6, o tamanho e o uso de cada parte.

![Divisão dos pacientes em treino, validação e teste](figuras/divisao.png)

Figura 3 — Divisão dos pacientes. Em cada rodada da validação cruzada, o modelo treina em 4 dobras, em cinza, e é avaliado na quinta, em laranja. O teste fica guardado até o fim. Fonte: elaboração própria; saída do caderno (seção 2.3.10).

Tabela 6 — Conjuntos de dados.

| Conjunto | Pacientes | Com HOS | Prevalência | Uso | Seção do caderno |
|---|---|---|---|---|---|
| Treino | 15.872 | 1.418 | 8,93% | Busca de hiperparâmetros e limiar e retreino final | 2.3.10 e 3.1.2 |
| Validação | as 5 dobras do treino | — | — | Escolha dos hiperparâmetros e do limiar (Figura 3) | 3.1.1 |
| Teste | 3.968 | 354 | 8,92% | Avaliação única dos modelos congelados | 3.2.2 |

Fonte: elaboração própria; saída do caderno (seção 2.3.10).

### Treinamento e validação cruzada

Já no treino, antes de qualquer uso do teste, o combinado ficou à frente do só estruturado, como mostra a Tabela 7 (seção 3.1.1).

Tabela 7 — AUPRC na validação cruzada, em média ± desvio-padrão nas 5 dobras, da combinação escolhida em cada modelo.

| Modelo | Combinação escolhida | AUPRC |
|---|---|---|
| XGBoost só estruturado | 37 | 0,231 ± 0,024 |
| XGBoost combinado | 5 | 0,306 ± 0,022 |
| Regressão logística | `C` = 0,01 | 0,186 ± 0,011 |

Fonte: elaboração própria; saída do caderno (seção 3.1.1).

A Figura 4 mostra o erro dos dois XGBoost caindo a cada árvore nas 5 rodadas, e a Figura 5, o treino final com todo o treino (seção 3.1.2). Depois, os modelos foram congelados com SHA-256, uma impressão digital que muda se o arquivo mudar.

![Perda por árvore na validação cruzada](figuras/perda_validacao_cruzada.png)

Figura 4 — Erro por árvore dos dois XGBoost na validação cruzada, no treino, em azul, e na validação, em laranja. Quando a curva laranja para de cair, novas árvores já não ajudam em pacientes novos. Fonte: elaboração própria; saída do caderno (seção 3.1.1).

![Perda no retreino final](figuras/perda_retreino.png)

Figura 5 — Erro por árvore no treino final dos dois XGBoost, com todo o treino. Cada curva termina no número de árvores escolhido. Fonte: elaboração própria; saída do caderno (seção 3.1.2).

### Resultados no teste e hipótese da QP1

O modelo com as notas foi melhor que o modelo só com dados estruturados. A AUPRC subiu de 0,219 para 0,273, como mostra a Figura 6.

A diferença foi de 0,0542, com IC 95% de 0,0149 a 0,0935 e valor-p de 0,0076. O intervalo não inclui o zero, então a hipótese nula foi rejeitada (seção 3.2.4). O ganho existe, mas o seu tamanho é incerto.

![AUPRC no teste por modelo](figuras/auprc_teste.png)

Figura 6 — AUPRC de cada modelo no teste. O ponto é o valor, e a linha é o IC 95%. Quanto mais à direita, melhor. A linha tracejada é o acaso. Fonte: elaboração própria; saída do caderno (seção 3.4).

Os dois modelos ainda erram muito. No limiar escolhido, os dois avisaram cerca de 80% dos pacientes com HOS. O combinado encontrou 289 dos 354 pacientes com HOS e deu 1.578 alarmes falsos. O só estruturado encontrou 281 e deu 1.742 alarmes falsos. Nos dois, a maior parte dos alertas seria falsa.

A Tabela 8 traz as medidas gerais de todos os modelos, e a Tabela 9, as medidas no limiar. Os modelos de referência, a regressão logística e o qSOFA, ficaram abaixo dos dois XGBoost.

Tabela 8 — Métricas sem limiar no teste.

| Modelo | AUPRC (IC 95%) | AUROC (IC 95%) | *Brier Score* (IC 95%) |
|---|---|---|---|
| XGBoost só estruturado | 0,219 (0,191–0,257) | 0,729 (0,702–0,756) | 0,076 (0,075–0,078) |
| XGBoost combinado | 0,273 (0,237–0,318) | 0,767 (0,741–0,792) | 0,075 (0,072–0,077) |
| Combinado com mascaramento de antibiótico e cultura (descritivo) | 0,271 (0,234–0,316) | 0,761 (0,736–0,786) | 0,075 (0,073–0,077) |
| Regressão logística (referência) | 0,181 (0,157–0,217) | 0,681 (0,652–0,709) | 0,078 (0,077–0,079) |
| qSOFA (referência) | 0,101 (0,094–0,111) | 0,547 (0,517–0,577) | — |
| Combinado com ajuste fino, variante A (exploratório) | 0,207 (0,179–0,244) | 0,711 (0,683–0,738) | 0,077 (0,076–0,078) |
| Com ajuste fino, variante B1, nota de risco (exploratório) | 0,218 (0,191–0,256) | 0,730 (0,702–0,756) | 0,076 (0,075–0,078) |

Maior é melhor, salvo no *Brier Score*. Fonte: elaboração própria; saída do caderno (seções 3.2.2 e 3.4).

Tabela 9 — Métricas no limiar de decisão, no teste.

| Modelo | Limiar | Sensibilidade | Especificidade | VPP | F1 | Acurácia | VP / FP / FN / VN |
|---|---|---|---|---|---|---|---|
| XGBoost só estruturado | 0,0619 | 0,794 (0,751–0,836) | 0,518 (0,501–0,534) | 0,139 (0,131–0,146) | 0,236 (0,224–0,249) | 0,543 (0,527–0,558) | 281 / 1.742 / 73 / 1.872 |
| XGBoost combinado | 0,0338 | 0,816 (0,777–0,856) | 0,563 (0,547–0,579) | 0,155 (0,147–0,163) | 0,260 (0,247–0,273) | 0,586 (0,571–0,601) | 289 / 1.578 / 65 / 2.036 |
| Combinado com mascaramento | 0,0342 | 0,805 (0,763–0,845) | 0,562 (0,546–0,578) | 0,153 (0,144–0,161) | 0,257 (0,243–0,269) | 0,584 (0,569–0,599) | 285 / 1.582 / 69 / 2.032 |
| Regressão logística | 0,0684 | 0,780 (0,737–0,822) | 0,451 (0,435–0,467) | 0,122 (0,115–0,129) | 0,211 (0,199–0,222) | 0,480 (0,465–0,495) | 276 / 1.984 / 78 / 1.630 |
| qSOFA | ≥ 2 critérios | 0,718 (0,669–0,766) | 0,342 (0,327–0,358) | 0,097 (0,090–0,103) | 0,170 (0,159–0,181) | 0,376 (0,361–0,390) | 254 / 2.377 / 100 / 1.237 |
| Ajuste fino, variante A (exploratório) | 0,0724 | 0,808 (0,766–0,847) | 0,465 (0,449–0,481) | 0,129 (0,122–0,135) | 0,222 (0,211–0,233) | 0,495 (0,480–0,510) | 286 / 1.934 / 68 / 1.680 |
| Ajuste fino, variante B1 (exploratório) | 0,0664 | 0,791 (0,749–0,833) | 0,516 (0,500–0,532) | 0,138 (0,130–0,145) | 0,235 (0,222–0,247) | 0,541 (0,525–0,556) | 280 / 1.748 / 74 / 1.866 |

VP, FP, FN e VN: verdadeiros positivos, falsos positivos, falsos negativos e verdadeiros negativos. Fonte: elaboração própria; saída do caderno (seções 3.2.2 e 3.4).

![Curvas de precisão–revocação e ROC](figuras/curvas_pr_roc.png)

Figura 7 — Curvas de precisão–revocação e ROC no teste. Curva mais alta, ou mais perto do canto superior esquerdo, é melhor. O ponto marca o limiar de cada modelo. Fonte: elaboração própria; saída do caderno (seção 3.2.5).

![Curvas de calibração](figuras/calibracao.png)

Figura 8 — Calibração no teste: o risco previsto contra o observado. Sobre a diagonal, o risco previsto acerta. Fonte: elaboração própria; saída do caderno (seção 3.2.6).

### Análises descritivas e exploratórias

Estas análises ajudam a entender o resultado, mas não decidem a hipótese. A Tabela 10 reúne as diferenças de AUPRC.

Tabela 10 — Diferenças de AUPRC no teste. Valores acima de zero favorecem o primeiro modelo da comparação.

| Comparação | Diferença | IC 95% | Tipo |
|---|---|---|---|
| Combinado menos só estruturado, o $\delta$ da QP1 | 0,0542 | 0,0149–0,0935 | Confirmatória |
| Combinado com mascaramento menos só estruturado, $\delta_{masc}$ | 0,0515 | 0,0123–0,0919 | Descritiva |
| $\delta$ só com quem entrou na UTI até 24 h depois da admissão, $\Delta t \le 24$ h, em 3.624 pacientes do teste, 305 com HOS | 0,0617 | 0,0172–0,1062 | Sensibilidade |
| Ajuste fino A menos combinado, $\delta_{ft}$ | −0,0668 | −0,1050 a −0,0283 | Exploratória |
| Ajuste fino A menos só estruturado | −0,0126 | −0,0302 a 0,0045 | Exploratória |
| Ajuste fino B1 menos combinado, $\delta_{ft}$ | −0,0552 | −0,0925 a −0,0172 | Exploratória |
| Ajuste fino B1 menos só estruturado | −0,0010 | −0,0116 a 0,0106 | Exploratória |

Fonte: elaboração própria; saída do caderno (seções 3.2.4, 3.2.7 e 3.3.15).

- Sem as palavras de antibiótico e cultura, o ganho quase não mudou. Ele não vem só dessas palavras.
- Só com os pacientes que entraram na UTI até 24 h depois da admissão, o ganho continuou.
- Com o ajuste fino, as duas variantes ficaram abaixo do combinado sem ajuste. A B1 ficou praticamente igual ao só estruturado.

Duas medidas mostram o que pesa em cada modelo. O SHAP mede quanto cada entrada empurra a previsão para cima ou para baixo (Figura 9, seção 3.3.3). A permutação mede quanto a AUPRC cai quando uma entrada é embaralhada (Figura 10, seção 3.3.4). Nas duas, o texto foi de longe a entrada mais importante do combinado. O SHAP médio do texto foi de 1,128, contra 0,188 da PaO₂, e embaralhar o texto derrubou a AUPRC em 0,143, contra 0,018 da PaO₂. Isso descreve o modelo, e não a causa da doença.

![Importância pelo SHAP](figuras/shap_barras.png)

Figura 9 — Importância de cada entrada pelo SHAP no teste, nos dois XGBoost e na regressão logística. Barra maior, mais peso na previsão. Fonte: elaboração própria; saída do caderno (seção 3.3.3).

![Importância por permutação](figuras/permutacao.png)

Figura 10 — Queda da AUPRC no teste ao embaralhar cada entrada, em média de 5 repetições, nos dois XGBoost. Barra maior, mais peso. Fonte: elaboração própria; saída do caderno (seção 3.3.4).

Na QP2, os dois XGBoost discordaram em 1.060 dos 3.968 pacientes do teste, ou seja, um deu alerta e o outro não. Em 30 desses casos, sorteados, a nota que mais mudou a predição foi classificada por regras de palavras, sem ninguém ler o texto (seções 3.3.6 a 3.3.8). Quando o texto acertou, apareceram mais a informação clínica fora das variáveis estruturadas (< 10) e a suspeita clínica documentada (< 10). Quando o texto errou, predominou a suspeita não confirmada, com a contagem omitida (complemento < 10). Para proteger os pacientes, contagens de 1 a 9 aparecem como "< 10", e uma contagem que permitiria deduzir outra abaixo de 10 também é omitida.

### Interpretação

Na AUROC, a medida mais usada nos outros estudos com notas, o ganho foi de 0,729 para 0,767. Isso vai na mesma direção de AMROLLAHI et al. (2020) e de WANG et al. (2022) e difere de QIN et al. (2021), em que o ClinicalBERT sem ajuste fino não trouxe ganho claro. A comparação não é direta, porque esses estudos preveem hora a hora a partir da entrada na UTI, com outros desfechos.

A sensibilidade da B1 no teste, 0,791, ficou um pouco abaixo de 0,80. Isso é esperado, porque o limiar foi escolhido no treino e não foi recalculado no teste.

### Ameaças à validade e limitações

Tabela 11 — Ameaças à validade.

| Validade | Ameaça |
|---|---|
| Conclusão | Com 354 pacientes com HOS no teste, o ganho foi detectado, mas o seu tamanho é impreciso. O IC não cobre a variação que outra divisão entre treino e teste traria |
| Construto | O rótulo aproxima a sepse a partir do prontuário. A remoção de "sepsis", "septic" e dos nomes de antibiótico e cultura não pegou as abreviações. O resultado vale para o ClinicalBERT com médias e para o ajuste fino testado. As categorias da QP2 vêm de palavras, sem leitura humana |
| Interna | O ClinicalBERT viu no pré-treino as notas dos pacientes do teste, sem os rótulos (ALSENTZER et al., 2019). O código não foi revisado por outra pessoa |
| Externa | Um só hospital, de 2001 a 2012, só com validação interna. O resultado pode não valer em outro hospital ou época |

Fonte: elaboração própria.

Três decisões mudaram o plano e são relatadas como desvios:

- o mascaramento de antibiótico e cultura foi decidido depois da busca e antes do teste, só pelo tempo disponível;
- a leitura humana dos casos da QP2 foi substituída pela classificação por regras;
- a variante B1 foi acrescentada depois da AUPRC da validação cruzada da variante A no treino e antes de qualquer uso do teste pelo ajuste fino, e por isso as duas variantes são relatadas.

## Conclusão

- QP1: as notas clínicas melhoraram a predição de HOS. A AUPRC subiu de 0,219 para 0,273, com $\delta = 0{,}0542$ (IC 95%: 0,0149–0,0935), e $H_0$ foi rejeitada.
- QP2: quando o texto acerta, aparecem mais a informação clínica fora das variáveis estruturadas e a suspeita clínica documentada. Quando erra, aparece a suspeita não confirmada. Esses padrões são hipóteses para estudos futuros.
- Ajuste fino: as duas variantes ficaram abaixo do combinado sem ajuste, sem mudar a resposta à QP1.

A principal contribuição é medir o ganho das notas para a HOS, com o tempo contado da admissão no hospital e uma única predição ao fim das primeiras 48 horas, o que não foi encontrado na literatura revisada. O estudo também deixa um protocolo que usa o teste uma única vez, com testes automáticos de vazamento e comparação pareada.

O estudo mede desempenho em dados passados, e não o efeito no cuidado dos pacientes. Com sensibilidade próxima de 0,80, a maior parte dos alertas seria falsa, o que pesa no uso real.

Ficam como trabalho futuro:

- validar em outras bases, como o MIMIC-IV-Note e o eICU-CRD, este analisado por WANG et al. (2022), se trouxerem notas comparáveis;
- medir o desempenho por faixa de horizonte e o efeito dos alertas no cuidado;
- testar outras formas de representar as notas, além do ClinicalBERT com médias;
- ler as notas dos casos da QP2.

### Declarações

Quanto aos itens 14, 18a, 18b e 19 do TRIPOD+AI (COLLINS et al., 2024):

- o estudo não teve financiamento, e não há conflitos de interesse;
- não houve envolvimento de pacientes nem do público;
- os dados são desidentificados, de acesso controlado, do MIMIC-III (JOHNSON et al., 2016a), sem contato com pacientes;
- não houve análise de equidade (*fairness*) nem por subgrupo, porque, com 354 casos de HOS no teste, as estimativas seriam instáveis, decisão tomada antes dos resultados.

## Como reproduzir

Para reproduzir o estudo, é preciso ter acesso credenciado ao MIMIC-III 1.4 no PhysioNet ([link acima](#link-para-a-versão-disponibilizada-do-dataset)), instalado num PostgreSQL local, no esquema `mimiciii`. O caderno se conecta pela variável de ambiente `MIMIC_DB_URL`, cujo padrão é `postgresql+psycopg2:///mimic`, e a senha do banco, se houver, fica nessa variável. O estudo rodou com Ubuntu 26.04.1, Python 3.14.4, PostgreSQL 18.6, CPU Intel Core i7-7700HQ, 15 GiB de RAM e GPU NVIDIA GeForce GTX 1050 Ti (4 GiB), usada só no ClinicalBERT, tudo local, sem serviços de nuvem.

O caderno gera os dados, as representações das notas e as predições em `data/`, e o andamento fica em `logs/`, as duas pastas fora do Git. As credenciais do banco também ficam fora do repositório.

O código está sob a licença MIT, no arquivo `LICENSE`. O PDF do artigo ficará em `artigo/artigo.pdf` depois da entrega. Os resultados relatados correspondem ao *commit* `e08b565`, o último que gravou saídas no caderno. Os *commits* seguintes só mudam texto, o que o `scripts/check_text_only.py` confere.

### 1. Ambiente virtual e bibliotecas

Os comandos abaixo rodam da raiz do repositório. As versões estão fixadas em `requirements.txt`, e o XGBoost vem do pacote `xgboost-cpu`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Conceitos do mimic-code (`mimiciii_derived`)

O estudo usa os conceitos derivados do mimic-code, construídos no schema `mimiciii_derived` do PostgreSQL. Os scripts não são copiados para este repositório, e fica registrado só o commit usado.

- Origem: https://github.com/MIT-LCP/mimic-code (licença MIT)
- Commit: `303d26c623dcc9c49cc0f204468d4acc2f063797` (01/09/2026)
- Pasta usada: `mimic-iii/concepts_postgres/`, mais `mimic-iii/concepts/diagnosis/ccs_multi_dx.csv.gz`, lido pelo script `diagnosis/ccs_multi_dx.sql`
- Alterações: nenhuma

Os comandos abaixo rodam da raiz deste repositório. A pasta `sql/mimic-code/` é ignorada pelo Git.

```bash
git clone https://github.com/MIT-LCP/mimic-code.git sql/mimic-code
git -C sql/mimic-code checkout 303d26c623dcc9c49cc0f204468d4acc2f063797
psql -d mimic -c "CREATE SCHEMA IF NOT EXISTS mimiciii_derived;"
cd sql/mimic-code/mimic-iii/concepts_postgres
psql -d mimic -X -v ON_ERROR_STOP=1 -f postgres-make-concepts.sql
```

Os scripts só leem o schema `mimiciii`, com os dados do MIMIC-III v1.4, e gravam em `mimiciii_derived`. A construção completa rodou em 29/10/2026 em 75 min, sem erros, e criou as 85 tabelas do script, nenhuma vazia. O passo mais lento foi `pivoted_fio2` (36 min). A seção 2.3.1 do caderno confere se a construção está completa.

### 3. Execução do caderno

No DataSpell, ou em outra IDE com Jupyter, configure o interpretador como `.venv/bin/python`, abra `notebooks/estudo.ipynb`, reinicie o kernel e execute todas as células em ordem. As representações das notas e a busca retomam de onde pararam. A Tabela 12 resume os tempos medidos de cada etapa. Somados, dão uma estimativa de cerca de 132 h de máquina, de 5 a 6 dias, para uma execução desde o início.

Tabela 12 — Tempos de máquina medidos por etapa.

| Etapa | Tempo |
|---|---|
| Conceitos do mimic-code | 75 min |
| Representações das notas com o ClinicalBERT (seção 2.3.15) | 3 h 50 min na GPU, estimadas em 19,6 a 21,3 h só na CPU |
| Representações das notas mascaradas | 3 h 33 min na GPU |
| Busca de hiperparâmetros e retreinos | 3 h 25 min |
| Teste da hipótese, explicabilidade, curvas, classificação da QP2, estatística descritiva e teste único do ajuste fino | cerca de 1 h 7 min |
| Subtotal sem o ajuste fino | cerca de 13 h |
| Ajuste fino, variante A | 59 h 50 min de relógio |
| Ajuste fino, variante B1 | 59 h 4 min de relógio |

Fonte: elaboração própria.

Os comandos abaixo gravam o andamento em `logs/`, que não vem com o repositório. Crie a pasta uma vez, da raiz do repositório:

```bash
mkdir -p logs
```

A execução normal, por script, roda sem GPU até antes da avaliação no teste do modelo com ajuste fino. Ela foi executada em 19/11/2026 em 1 h 56 min, com as representações já em disco, e o log em `logs/execucao_final.out` é lido depois pelo modo de apresentação:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "## 1. Dependências" --save-outputs --no-save-from "#### 3.3.9 Modelo com ajuste fino" --stop-at "#### 3.3.14 Avaliação única no teste do modelo com ajuste fino" > logs/execucao_final.out 2>&1
```

A execução completa, por script, roda sem GPU do início ao fim do caderno, até a 3.4, com o teste único do ajuste fino e o relato, e grava as saídas em todas as células. Ela foi executada em 03/12/2026 em 1 h 31 min, com as representações das notas e os ajustes finos já em disco, e gravou as saídas do *commit* dos resultados (`e08b565`). As predições do teste já gravadas não são regravadas, só conferidas:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "## 1. Dependências" --save-outputs > logs/execucao_final.out 2>&1
```

O modo de apresentação roda sem banco, sem GPU e sem internet. Ele percorre o caderno lendo do disco os modelos, as representações e as medidas gravados pela execução normal, sem refazer a predição do teste. No DataSpell, use `PRESENTATION = True` na seção 2.1. Por script, `CHECKS_LOG` aponta para o log da execução normal e, sem ele, vale `logs/execucao_final.out`. O modo foi testado em 21/11/2026, depois do teste único do ajuste fino, e levou 16 s, em 85 células:

```bash
CUDA_VISIBLE_DEVICES="" PRESENTATION=1 CHECKS_LOG=logs/execucao_final.out .venv/bin/python scripts/run_notebook.py --from "### 2.3" --with-data > logs/apresentacao.out 2>&1
```

Os testes rodam dentro do caderno, a cada execução. A função `check` interrompe a execução se alguma regra falhar, inclusive as sete regras de vazamento, e os casos inventados que provam cada regra ficam na seção 2.2.

No ajuste fino exploratório, o teste único das duas variantes levou 18 min 58 s sem GPU. Os comandos, com as variáveis que liberam o treino (`FINETUNE=1` e `FINETUNE_B1=1`) e a trava de prazo da B1, estão no `CLAUDE.md`, seção "Comandos".

## Referências

Em ABNT, as obras citadas neste README e no caderno.

ALSENTZER, E. et al. Publicly available clinical BERT embeddings. In: CLINICAL NATURAL LANGUAGE PROCESSING WORKSHOP, 2., 2019, Minneapolis. *Proceedings of the 2nd Clinical Natural Language Processing Workshop*. Minneapolis: Association for Computational Linguistics, jun. 2019. p. 72-78. DOI: 10.18653/v1/W19-1909.

AMROLLAHI, F. et al. Contextual embeddings from clinical notes improves prediction of sepsis. *AMIA Annual Symposium Proceedings*, v. 2020, p. 197-202, 2020. Disponível em: https://pmc.ncbi.nlm.nih.gov/articles/PMC8075484/.

APOSTOLOVA, E.; VELEZ, T. Toward automated early sepsis alerting: identifying infection patients from nursing notes. In: BIONLP WORKSHOP, 16., 2017, Vancouver. *Proceedings of the 16th BioNLP Workshop*. Vancouver: Association for Computational Linguistics, ago. 2017. p. 257-262. DOI: 10.18653/v1/W17-2332.

CENTERS FOR DISEASE CONTROL AND PREVENTION (CDC). Division of Healthcare Quality Promotion. *Hospital toolkit for adult sepsis surveillance*. CDC, maio 2018. Disponível em: https://www.cdc.gov/sepsis/media/pdfs/Sepsis-Surveillance-Toolkit-Aug-2018-508.pdf. Acesso em: 21 nov. 2026.

CHAPMAN, W. W. et al. A simple algorithm for identifying negated findings and diseases in discharge summaries. *Journal of Biomedical Informatics*, v. 34, n. 5, p. 301-310, out. 2001. DOI: 10.1006/jbin.2001.1029.

COLLINS, G. S. et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, v. 385, e078378, abr. 2024. DOI: 10.1136/bmj-2023-078378.

FREY, N. et al. Interpretable feature extraction from clinical notes for sepsis prediction: comparing rule-based, LLM, and hybrid approaches. In: MEDICAL INFORMATICS EUROPE, 2026, Gênova. *Opening the personal gate between technology and health care: proceedings of MIE 2026*. maio 2026. p. 989-993. (Studies in Health Technology and Informatics, v. 336). DOI: 10.3233/SHTI260327.

GINESTRA, J. C. et al. Hospital-onset sepsis warrants expanded investigation and consideration as a unique clinical entity. *Chest*, v. 165, n. 6, p. 1421-1430, jun. 2024. DOI: 10.1016/j.chest.2024.01.028.

HAQ, N. U.; KHAN, M. U. G.; WAHLA, S. Q. SepsisSense: LLM-aided summarization of clinical notes for early sepsis prediction integrated with structured data. *IEEE Access*, v. 14, p. 49483-49496, 2026. DOI: 10.1109/ACCESS.2026.3671794.

HARKEMA, H. et al. ConText: an algorithm for determining negation, experiencer, and temporal status from clinical reports. *Journal of Biomedical Informatics*, v. 42, n. 5, p. 839-851, out. 2009. DOI: 10.1016/j.jbi.2009.05.002.

JOHNSON, A. E. W. et al. MIMIC-III, a freely accessible critical care database. *Scientific Data*, v. 3, 160035, maio 2016a. DOI: 10.1038/sdata.2016.35.

JOHNSON, A.; POLLARD, T.; MARK, R. *MIMIC-III Clinical Database*. Versão 1.4. PhysioNet, 2016b. DOI: 10.13026/C2XW26.

MARKWART, R. et al. Epidemiology and burden of sepsis acquired in hospitals and intensive care units: a systematic review and meta-analysis. *Intensive Care Medicine*, v. 46, n. 8, p. 1536-1551, ago. 2020. DOI: 10.1007/s00134-020-06106-2.

PAGE, D. B.; DONNELLY, J. P.; WANG, H. E. Community-, healthcare-, and hospital-acquired severe sepsis hospitalizations in the University HealthSystem Consortium. *Critical Care Medicine*, v. 43, n. 9, p. 1945-1951, set. 2015. DOI: 10.1097/CCM.0000000000001164.

PHYSIONET. *PhysioNet Credentialed Health Data Use Agreement 1.5.0*. PhysioNet, 2026. Disponível em: https://physionet.org/content/mimiciii/view-dua/1.4/. Acesso em: 21 nov. 2026.

POLLARD, T. et al. PhysioNet as a global platform for biomedical research. *Nature Health*, v. 1, n. 8, p. 792-795, ago. 2026. DOI: 10.1038/s44360-026-00096-z.

QIN, F. et al. *Improving early sepsis prediction with multi modal learning*. 2021. arXiv:2107.11094.

RHEE, C. et al. Epidemiology of hospital-onset versus community-onset sepsis in U.S. hospitals and association with mortality: a retrospective analysis using electronic clinical data. *Critical Care Medicine*, v. 47, n. 9, p. 1169-1176, set. 2019. DOI: 10.1097/CCM.0000000000003817.

SEYMOUR, C. W. et al. Assessment of clinical criteria for sepsis: for the Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*, v. 315, n. 8, p. 762-774, fev. 2016. DOI: 10.1001/jama.2016.0288.

SINGER, M. et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*, v. 315, n. 8, p. 801-810, fev. 2016. DOI: 10.1001/jama.2016.0287.

WANG, Y. et al. *Integrating physiological time series and clinical notes with transformer for early prediction of sepsis*. 2022. arXiv:2203.14469.

YAN, M. Y.; GUSTAD, L. T.; NYTRØ, Ø. Sepsis prediction, early detection, and identification using clinical text for machine learning: a systematic review. *Journal of the American Medical Informatics Association*, v. 29, n. 3, p. 559-575, mar. 2022. DOI: 10.1093/jamia/ocab236.
