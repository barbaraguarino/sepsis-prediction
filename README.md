# Sepsis Prediction

Este repositório traz o estudo de predição de sepse de início hospitalar no MIMIC-III, que compara um XGBoost só com dados estruturados e um XGBoost com dados estruturados e notas clínicas. Todo o estudo está no caderno [`notebooks/estudo.ipynb`](notebooks/estudo.ipynb).

## Motivação e Objetivo

A sepse é uma disfunção orgânica com risco de vida causada por uma resposta desregulada do organismo a uma infecção. Na prática, ela é reconhecida quando um paciente com infecção suspeita tem um aumento agudo de pelo menos 2 pontos no escore SOFA (*Sequential Organ Failure Assessment*), que soma a disfunção de seis sistemas do corpo (SINGER et al., 2016). Este estudo trata da sepse de início hospitalar (*hospital-onset sepsis*, HOS), que se desenvolve mais de 48 horas depois da admissão no hospital, ao contrário da sepse que o paciente já traz ao chegar (GINESTRA et al., 2024).

A distinção importa porque os pacientes com HOS têm desfechos piores que os com sepse comunitária. Eles precisam mais de ventilação mecânica e de internação em Unidade de Terapia Intensiva (UTI), ficam internados por mais tempo e morrem mais (GINESTRA et al., 2024), com maior custo hospitalar (PAGE; DONNELLY; WANG, 2015). O reconhecimento também é mais difícil. O paciente já internado costuma ter alterações causadas pela doença que motivou a internação, e os sinais novos se confundem com os antigos, o que atrasa o tratamento (GINESTRA et al., 2024).

O prontuário eletrônico reúne dados estruturados, como sinais vitais e exames, e notas clínicas em texto livre (YAN; GUSTAD; NYTRØ, 2022). A maioria dos modelos de predição de sepse usa só os dados estruturados (AMROLLAHI et al., 2020), embora haja evidência de que as notas trazem informação complementar (AMROLLAHI et al., 2020; YAN; GUSTAD; NYTRØ, 2022). Nos trabalhos revisados, esse ganho não foi avaliado para a HOS como entidade distinta, com o tempo contado a partir da admissão hospitalar, nem foram examinados os casos em que o texto muda a predição.

O objetivo do estudo é avaliar o valor incremental da informação extraída de notas clínicas, em relação aos dados estruturados, para a predição de HOS em pacientes adultos de UTI. Para isso, compara um modelo só com dados estruturados e um modelo combinado, com dados estruturados e notas, e caracteriza os casos em que o texto altera a predição.

Na formulação GQM (*Goal-Question-Metric*), o estudo analisa dois modelos preditivos de HOS, só com dados estruturados e combinado, com o propósito de avaliar o valor incremental agregado pelas notas clínicas. Esse valor é medido pelo desempenho preditivo, expresso pela área sob a curva de precisão–revocação (AUPRC), e pela mudança de predição caso a caso, do ponto de vista do pesquisador em aprendizado de máquina aplicado à saúde. O contexto são os pacientes adultos cuja primeira passagem pela UTI começa até 48 horas depois da admissão hospitalar, sem sepse iniciada nessas 48 horas, na base MIMIC-III.

O objetivo se desdobra em duas perguntas de pesquisa. A QP1, confirmatória, pergunta qual é o valor incremental da informação extraída das notas clínicas, em relação aos dados estruturados, para a predição de HOS em pacientes adultos de UTI sem sepse iniciada na janela de observação. Ela tem hipótese formal, testada pela diferença de AUPRC no conjunto de teste. A QP2, exploratória, pergunta em quais casos específicos essa informação textual altera a predição do modelo. Não tem hipótese e é respondida pela inspeção, por regras, dos pacientes em que os dois modelos discordam.

## Descrição do Dataset

### Descrição dos dados

Para responder às duas perguntas, o estudo usou o MIMIC-III (*Medical Information Mart for Intensive Care III*), versão 1.4 (JOHNSON; POLLARD; MARK, 2016b). A base reúne dados desidentificados de pacientes internados em unidades de cuidados críticos do Beth Israel Deaconess Medical Center, em Boston (EUA), entre 2001 e 2012 (JOHNSON et al., 2016a). Nos mesmos pacientes, ela traz dados estruturados e notas clínicas em texto livre, as duas fontes comparadas no estudo. A base foi instalada localmente no PostgreSQL, com os conceitos derivados do mimic-code, como descrito em [Como reproduzir](#como-reproduzir).

A unidade de análise é o paciente, representado pela internação hospitalar que contém a sua primeira passagem pela UTI. Cada paciente corresponde a uma linha, uma predição e uma contagem. O tempo zero ($t_0$) é a admissão hospitalar, e a predição é feita ao fim das primeiras 48 horas da internação, no instante $t_0 + 48$ h. Os critérios de inclusão e exclusão foram aplicados na ordem da Tabela 1.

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

O rótulo vale 1 quando o paciente desenvolve HOS depois da janela de observação, pelos critérios do Sepsis-3 (SINGER et al., 2016), operacionalizados com base em SEYMOUR et al. (2016). O primeiro critério é a infecção suspeita, isto é, um antibiótico novo combinado com a coleta de uma cultura, com até 24 h ou 72 h entre os dois, conforme a ordem. O segundo é o aumento de pelo menos 2 pontos no SOFA, calculado hora a hora entre 48 h antes e 24 h depois do início da infecção. Na coorte final, 1.772 dos 19.840 pacientes tiveram HOS (8,93%).

Todas as entradas dos modelos vêm da janela de observação, $[t_0, t_0 + 48\text{ h})$. Os dois modelos recebem as mesmas 15 variáveis estruturadas, que são a idade, o sexo e o pior valor da janela das variáveis dos seis componentes do SOFA (SINGER et al., 2016). Essas variáveis são PaO₂, FiO₂ e ventilação mecânica; plaquetas; bilirrubina; pressão arterial média e as doses de dopamina, dobutamina, epinefrina e norepinefrina; Escala de Coma de Glasgow; creatinina e débito urinário.

Só o modelo combinado recebe também o texto, formado pelas notas clínicas disponíveis na janela, salvo o resumo de alta. As notas são representadas por vetores de 768 dimensões do ClinicalBERT (ALSENTZER et al., 2019). O valor 768 é o tamanho da camada no arquivo de configuração do *checkpoint* fixado, a revisão `0aa3af6`, que também fixa o limite de 512 *tokens* por entrada.

### Etapas de preparação dos dados ou pré-processamento

A extração foi feita em SQL, só de leitura, com os critérios 1 a 4, e o resto foi feito em pandas, nas células do caderno. A idade foi contada em anos completos, e as idades desidentificadas, acima de 89 anos, passaram a valer 90 (JOHNSON et al., 2016a). O rótulo e o critério 5 vieram dos episódios de infecção suspeita, do SOFA hora a hora e da subida de 2 pontos, com as convenções do mimic-code. De cada variável estruturada ficou o pior valor na janela. Os valores impossíveis viraram ausentes pelos limites dos scripts do mimic-code, e os ausentes continuaram ausentes nos XGBoost, que os tratam de forma nativa.

Das notas, entraram as que ficaram disponíveis dentro da janela, sem as marcadas como erro. As sentenças com "sepsis" ou "septic" foram removidas, para que o texto não entregasse o rótulo (WANG et al., 2022). As categorias de nota entraram por cobertura de pelo menos 5% dos pacientes, calculada só no treino. Cada nota foi dividida em blocos de até 128 *tokens*, e o vetor de cada bloco é o do *token* [CLS] da última camada do ClinicalBERT, usado só em inferência. A nota é representada pela média dos seus blocos, como AMROLLAHI et al. (2020) fazem dentro de cada nota, e o paciente, pela média das suas notas. Por decisão do estudo, todas as notas têm o mesmo peso.

Os pacientes foram divididos em treino (80%) e teste (20%), com estratificação pelo rótulo e semente 42. Testes automáticos de vazamento, em sete regras, rodam no caderno a cada execução.

### Link para a versão disponibilizada do dataset

O MIMIC-III Clinical Database, versão 1.4, está no PhysioNet (POLLARD et al., 2026), em <https://doi.org/10.13026/C2XW26> (JOHNSON; POLLARD; MARK, 2016b).

A base é de acesso restrito. Ela exige credenciamento no PhysioNet e a assinatura do termo de uso, que proíbe dar acesso aos dados a terceiros e tentar identificar pacientes (PHYSIONET, 2026). Por isso, **nenhum dado do MIMIC-III está neste repositório**, nem tabelas, nem notas, nem predições por paciente. As saídas gravadas do caderno mostram só agregados.

### Limitações e possíveis vieses

Os dados vêm de um único hospital, de 2001 a 2012, e o estudo teve só validação interna, de modo que o desempenho pode não se manter em outro hospital, período ou prática de registro. O critério 4 tende a excluir os pacientes que pioram e morrem cedo, o que é um viés de seleção. A prevalência de HOS (8,93%) fica acima da referência de cerca de 5,7% (MARKWART et al., 2020). A diferença é compatível com um rótulo mais amplo que a sepse clínica, mas também com população e definição diferentes. Como o componente do SOFA sem medida vale 0 ponto, o critério 5 e o rótulo podem ter sido inflados. Por fim, o ClinicalBERT foi pré-treinado com as notas do próprio MIMIC-III, inclusive as dos pacientes do teste, sem os rótulos (ALSENTZER et al., 2019).

## Modelo de aprendizado de máquina

### Formalização matemática

Com esses dados, a tarefa é uma classificação binária, com uma predição por paciente no instante $t_0 + 48$ h. Para cada paciente $i$ da coorte, definem-se:

- $y_i \in \{0, 1\}$ é o rótulo: 1 se o paciente desenvolve HOS depois da janela de observação, 0 caso contrário;
- $\mathbf{x}_i \in \mathbb{R}^{15}$ é o vetor das 15 variáveis estruturadas da janela (uma componente pode ficar ausente);
- $\mathbf{z}_i \in \mathbb{R}^{768}$ é a representação das notas do paciente, definida abaixo.

Para a representação do texto, seja $N_i$ o conjunto das notas do paciente $i$ na janela, nas categorias escolhidas, e $B_n$ o conjunto dos blocos de até 128 *tokens* da nota $n$. Seja ainda $\mathbf{h}(b) \in \mathbb{R}^{768}$ o vetor do *token* [CLS] na última camada do ClinicalBERT para o bloco $b$. A representação do paciente é

$$\mathbf{z}_i = \frac{1}{|N_i|} \sum_{n \in N_i} \left( \frac{1}{|B_n|} \sum_{b \in B_n} \mathbf{h}(b) \right)$$

Em palavras, o vetor de cada nota é a média dos vetores dos seus blocos, e o do paciente é a média dos vetores das suas notas, de modo que toda nota pesa igual, seja curta ou longa. Os termos $|N_i|$ e $|B_n|$ são as quantidades de notas e de blocos. Sem nenhuma nota, as 768 componentes de $\mathbf{z}_i$ ficam ausentes.

Os dois modelos comparados usam o mesmo algoritmo, o XGBoost, que soma as saídas de $K$ árvores de decisão, cada uma corrigindo o erro das anteriores:

$$\hat{p}_i = \sigma\!\left( \sum_{k=1}^{K} f_k(\mathbf{u}_i) \right), \qquad \sigma(s) = \frac{1}{1 + e^{-s}}$$

em que $\hat{p}_i$ é a probabilidade estimada de HOS, $f_k$ é a $k$-ésima árvore, $K$ é o número de árvores (`n_estimators`) e $\sigma$ é a função logística, que leva a soma das árvores para o intervalo de 0 a 1. O que distingue os dois tratamentos é a entrada $\mathbf{u}_i$. No modelo só estruturado, $\mathbf{u}_i = \mathbf{x}_i$, com 15 entradas. No modelo combinado, $\mathbf{u}_i = [\mathbf{x}_i; \mathbf{z}_i]$ é a concatenação das duas listas, com 15 + 768 = 783 entradas (QIN et al., 2021).

As árvores são ajustadas minimizando a entropia cruzada binária no treino, que pune mais quanto mais confiante e errada for a probabilidade:

$$\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log \hat{p}_i + (1 - y_i) \log (1 - \hat{p}_i) \right]$$

com $n$ o número de pacientes do treino.

O paciente é classificado como positivo quando $\hat{p}_i \ge \tau$. O limiar $\tau$ de cada modelo é escolhido nas predições fora da dobra do treino. Entre os valores com sensibilidade de pelo menos 0,80, vence o de maior F1 e, em empate, o maior.

A hipótese da QP1 é formulada sobre $\delta = AUPRC_{comb} - AUPRC_{est}$, a diferença de AUPRC entre o modelo combinado e o só estruturado nos mesmos pacientes do teste:

- $H_0$: $\delta = 0$ (as notas não mudam a AUPRC);
- $H_1$: $\delta \ne 0$ (bicaudal, $\alpha = 0{,}05$).

$H_0$ é rejeitada quando o intervalo de confiança de 95% de $\delta$ não contém o zero.

O XGBoost é o mesmo nos dois tratamentos, para que a diferença de desempenho reflita só a presença das notas. Ele trata valores ausentes de forma nativa e foi usado por QIN et al. (2021), que combinam texto e dados estruturados na predição de sepse. O ClinicalBERT foi pré-treinado com notas clínicas do próprio MIMIC-III (ALSENTZER et al., 2019) e roda localmente, sem enviar texto a serviços externos. Nenhuma técnica de rebalanceamento de classes foi usada. O desbalanceamento é tratado pela AUPRC, pela estratificação e pelo limiar, e rebalancear exigiria recalibrar as probabilidades (COLLINS et al., 2024).

Duas referências de comparação entram de forma descritiva, fora do teste de hipótese. A regressão logística com regularização L2 usa só as 15 variáveis estruturadas, com imputação pela mediana e padronização ajustadas só nas dobras de treino. O qSOFA é um escore clínico sem treino, que dá 1 ponto para cada critério (frequência respiratória ≥ 22/min, pressão sistólica ≤ 100 mmHg, Glasgow ≤ 13), com corte de 2 ou mais pontos (SEYMOUR et al., 2016).

Um terceiro XGBoost combinado, exploratório, usa o ClinicalBERT ajustado à tarefa com os rótulos do treino, em vez de só em inferência. Cada paciente do treino recebe a representação de um ajuste feito sem ele. Das duas variantes, a A segue o que foi fixado no plano, e a B1 usa como entrada o escore de HOS do texto por paciente, como no FBERTM de QIN et al. (2021). O modelo é descritivo, foi avaliado no teste uma única vez e não muda nenhum resultado dos modelos principais. No teste, as duas variantes ficaram abaixo do combinado sem ajuste fino, como mostra a seção Avaliação.

### Método de validação

A validação partiu de uma divisão única em treino (80%) e teste (20%), por paciente e estratificada pelo rótulo (semente 42), de modo que nenhum paciente aparece nos dois conjuntos. Dentro do treino, uma validação cruzada estratificada de 5 dobras, as mesmas para todos os modelos, serviu à busca de hiperparâmetros e à escolha do limiar. Toda etapa que aprende com os dados, como a imputação, a padronização e a escolha das categorias de nota, foi ajustada só nas dobras de treino de cada rodada. Depois, cada modelo foi retreinado no treino inteiro, com os hiperparâmetros e o limiar escolhidos. O teste foi usado uma única vez, na avaliação final, com os modelos congelados antes, e nenhuma decisão de modelagem usou o teste.

O desenho é pareado. Os dois tratamentos foram avaliados nos mesmos pacientes do teste, e o intervalo de $\delta$ vem de um *bootstrap* pareado e estratificado pelo rótulo, que sorteia pacientes com reposição B = 10.000 vezes (semente 42) e usa os percentis 2,5% e 97,5%.

### Hiperparâmetros

A busca foi aleatória, com 50 combinações sorteadas com a semente 42, as mesmas nos dois XGBoost, e venceu a de maior AUPRC média nas 5 dobras. O objetivo foi `binary:logistic`, a entropia cruzada binária, com `tree_method="hist"`, e os demais hiperparâmetros ficaram no padrão da biblioteca.

| Hiperparâmetro | Faixa |
|---|---|
| `max_depth` (profundidade máxima da árvore) | inteiro de 3 a 8 |
| `min_child_weight` (peso mínimo por folha) | 1 a 10 |
| `gamma` (redução mínima da perda para dividir um nó) | 0 a 5 |
| `learning_rate` (taxa de aprendizado) | 0,01 a 0,3, em escala logarítmica |
| `n_estimators` (número de árvores, $K$) | inteiro de 100 a 1.000 |
| `subsample` (fração de pacientes por árvore) | 0,6 a 1,0 |
| `colsample_bytree` (fração de variáveis por árvore) | 0,3 a 1,0 |

Na regressão logística, o inverso da força da regularização, `C`, foi escolhido entre 10⁻⁴ e 10², em potências de 10. Foram escolhidas a combinação 37 no XGBoost só estruturado, a combinação 5 no combinado e `C` = 0,01 na regressão logística. Os valores de cada combinação estão na seção 2.4 do caderno.

### Medidas de desempenho

A medida principal é a AUPRC, a área sob a curva de precisão–revocação, calculada como precisão média (`average_precision_score`). Com a HOS em cerca de 9% dos pacientes, a AUPRC mostra melhor que a AUROC o desempenho na classe rara, e um modelo que sorteia ao acaso tem AUPRC próxima da prevalência. As medidas secundárias são a AUROC, a área sob a curva ROC, e, no limiar, a sensibilidade, a especificidade, a precisão ou valor preditivo positivo (VPP), o F1 e a acurácia, mais a matriz de confusão. A calibração foi medida pelo *Brier Score* e pela curva de calibração suavizada (LOWESS). Todas as medidas foram calculadas no conjunto de teste, com intervalo de confiança de 95% do mesmo *bootstrap* pareado.

## Avaliação

### Amostras usadas para treinamento, validação e teste

*Tabela 2 — Conjuntos de dados.*

| Conjunto | Pacientes | Com HOS | Prevalência | Uso |
|---|---|---|---|---|
| Treino | 15.872 | 1.418 | 8,93% | Busca de hiperparâmetros e limiar (validação cruzada de 5 dobras) e retreino final |
| Validação | as 5 dobras do treino | — | — | Em cada rodada, o modelo treina em 4 dobras e é avaliado na quinta; as predições fora da dobra cobrem cada paciente do treino uma vez |
| Teste | 3.968 | 354 | 8,92% | Avaliação única dos modelos congelados |

Fonte: elaboração própria; saída do caderno (seção 2.3.10); Análise e Interpretação do Estudo.

Os dois XGBoost e a regressão logística passaram pela mesma busca, nas mesmas dobras, com a mesma regra de limiar. Os modelos escolhidos foram retreinados no treino inteiro e congelados com SHA-256, uma impressão digital dos arquivos que muda se qualquer byte mudar. Depois, foram avaliados uma única vez no teste. As sete regras de vazamento passaram sem violação em todas as execuções.

A Figura 1 mostra o horizonte de predição, o tempo entre o fim da janela de observação e o início da HOS, nos pacientes com HOS da coorte e do teste.

![Horizonte de predição](figuras/horizonte.png)

Figura 1. Horizonte de predição, em faixas de 24 h. Fonte: saída do caderno (seção 3.2, estatística descritiva da coorte).

### Medidas de desempenho

Na validação cruzada, a combinação escolhida teve AUPRC de 0,231 ± 0,024 no XGBoost só estruturado, 0,306 ± 0,022 no combinado e 0,186 ± 0,011 na regressão logística, em média ± desvio-padrão nas 5 dobras. A Figura 2 mostra a perda por árvore nas 5 rodadas da combinação escolhida.

![Perda por árvore na validação cruzada](figuras/perda_validacao_cruzada.png)

Figura 2. Perda por árvore (entropia cruzada binária) dos dois XGBoost, no treino (azul) e na validação (laranja). Fonte: saída do caderno (seção 3.1).

No conjunto de teste, com 3.968 pacientes e 354 com HOS, os intervalos de confiança de 95% (IC 95%) vêm do *bootstrap*.

*Tabela 3 — Métricas sem limiar no teste.*

| Modelo | AUPRC (IC 95%) | AUROC (IC 95%) | *Brier Score* (IC 95%) |
|---|---|---|---|
| XGBoost só estruturado | 0,219 (0,191–0,257) | 0,729 (0,702–0,756) | 0,076 (0,075–0,078) |
| XGBoost combinado | 0,273 (0,237–0,318) | 0,767 (0,741–0,792) | 0,075 (0,072–0,077) |
| Combinado com mascaramento de antibiótico e cultura (descritivo) | 0,271 (0,234–0,316) | 0,761 (0,736–0,786) | 0,075 (0,073–0,077) |
| Regressão logística (referência) | 0,181 (0,157–0,217) | 0,681 (0,652–0,709) | 0,078 (0,077–0,079) |
| qSOFA (referência) | 0,101 (0,094–0,111) | 0,547 (0,517–0,577) | — |
| Combinado com ajuste fino, variante A (exploratório) | 0,207 (0,179–0,244) | 0,711 (0,683–0,738) | 0,077 (0,076–0,078) |
| Com ajuste fino, variante B1, nota de risco (exploratório) | 0,218 (0,191–0,256) | 0,730 (0,702–0,756) | 0,076 (0,075–0,078) |

Fonte: elaboração própria; saída do caderno (seção 3.4); Análise e Interpretação do Estudo (Tabela 21.1).

*Tabela 4 — Métricas no limiar de decisão, no teste.* O limiar foi escolhido no treino e não foi recalculado no teste.

| Modelo | Limiar | Sensibilidade | Especificidade | VPP | F1 | Acurácia | VP / FP / FN / VN |
|---|---|---|---|---|---|---|---|
| XGBoost só estruturado | 0,0619 | 0,794 (0,751–0,836) | 0,518 (0,501–0,534) | 0,139 (0,131–0,146) | 0,236 (0,224–0,249) | 0,543 (0,527–0,558) | 281 / 1.742 / 73 / 1.872 |
| XGBoost combinado | 0,0338 | 0,816 (0,777–0,856) | 0,563 (0,547–0,579) | 0,155 (0,147–0,163) | 0,260 (0,247–0,273) | 0,586 (0,571–0,601) | 289 / 1.578 / 65 / 2.036 |
| Combinado com mascaramento | 0,0342 | 0,805 (0,763–0,845) | 0,562 (0,546–0,578) | 0,153 (0,144–0,161) | 0,257 (0,243–0,269) | 0,584 (0,569–0,599) | 285 / 1.582 / 69 / 2.032 |
| Regressão logística | 0,0684 | 0,780 (0,737–0,822) | 0,451 (0,435–0,467) | 0,122 (0,115–0,129) | 0,211 (0,199–0,222) | 0,480 (0,465–0,495) | 276 / 1.984 / 78 / 1.630 |
| qSOFA | ≥ 2 critérios | 0,718 (0,669–0,766) | 0,342 (0,327–0,358) | 0,097 (0,090–0,103) | 0,170 (0,159–0,181) | 0,376 (0,361–0,390) | 254 / 2.377 / 100 / 1.237 |
| Ajuste fino, variante A (exploratório) | 0,0724 | 0,808 (0,766–0,847) | 0,465 (0,449–0,481) | 0,129 (0,122–0,135) | 0,222 (0,211–0,233) | 0,495 (0,480–0,510) | 286 / 1.934 / 68 / 1.680 |
| Ajuste fino, variante B1 (exploratório) | 0,0664 | 0,791 (0,749–0,833) | 0,516 (0,500–0,532) | 0,138 (0,130–0,145) | 0,235 (0,222–0,247) | 0,541 (0,525–0,556) | 280 / 1.748 / 74 / 1.866 |

VP, FP, FN e VN: verdadeiros positivos, falsos positivos, falsos negativos e verdadeiros negativos. Fonte: elaboração própria; saída do caderno (seção 3.4); Análise e Interpretação do Estudo (Tabela 21.2).

No teste da hipótese da QP1, a diferença foi $\delta = 0{,}0542$ (IC 95%: 0,0149–0,0935), com valor-p bicaudal do *bootstrap* de 0,0076. Como o intervalo fica inteiro acima de zero, $H_0$ foi rejeitada. Neste conjunto de teste, as notas clínicas aumentaram a AUPRC.

A Figura 3 traz as curvas de precisão–revocação e ROC no teste, com o limiar de cada modelo marcado, e a Figura 4, as curvas de calibração.

![Curvas de precisão–revocação e ROC](figuras/curvas_pr_roc.png)

Figura 3. Curvas de precisão–revocação e ROC no teste. A linha tracejada é a prevalência de HOS, e a diagonal, o acaso. Fonte: saída do caderno (seção 3.2).

![Curvas de calibração](figuras/calibracao.png)

Figura 4. Curvas de calibração no teste, suavizadas pelo LOWESS. A diagonal é a calibração perfeita. Fonte: saída do caderno (seção 3.2).

As demais análises são descritivas ou exploratórias e não decidem sobre a hipótese. Com o mascaramento de antibiótico e cultura nas notas, $\delta_{masc} = 0{,}0515$ (IC 95%: 0,0123–0,0919) ficou próximo de $\delta$, e o ganho não parece depender só desses termos. Na análise de sensibilidade com $\Delta t \le 24$ h, feita em 3.624 pacientes do teste, 305 com HOS, a diferença foi $\delta = 0{,}0617$ (IC 95%: 0,0172–0,1062).

Na explicabilidade por SHAP, o texto, somado nas 768 dimensões, foi a entrada de maior contribuição média no XGBoost combinado, com 1,128 em log-odds, seguido de PaO₂ (0,188) e do débito urinário (0,161). O SHAP descreve o modelo, não causas no paciente. A Figura 5 mostra a importância média de cada entrada.

![Importância pelo SHAP](figuras/shap_barras.png)

Figura 5. Média do valor absoluto do SHAP no teste, por entrada, nos três modelos. Fonte: saída do caderno (seção 3.3).

Na QP2, os dois XGBoost discordaram no limiar em 1.060 dos 3.968 pacientes do teste. Os 30 casos sorteados foram classificados por regras, sem leitura humana. Quando o texto corrigiu o modelo, as categorias mais frequentes foram a informação clínica fora das variáveis estruturadas (< 10) e a suspeita clínica documentada (< 10). Quando o texto introduziu erro, predominou a suspeita não confirmada, com a contagem omitida (complemento < 10).

O ajuste fino também foi analisado de forma exploratória. As diferenças $\delta_{ft} = AUPRC_{comb,ft} - AUPRC_{comb}$ e $AUPRC_{comb,ft} - AUPRC_{est}$ são descritivas, com IC 95% e sem valor-p, no mesmo *bootstrap* pareado do teste da QP1. Na variante A, $\delta_{ft} = -0{,}0668$ (IC 95%: −0,1050 a −0,0283) e $AUPRC_{comb,ft} - AUPRC_{est} = -0{,}0126$ (IC 95%: −0,0302 a 0,0045). Na variante B1, $\delta_{ft} = -0{,}0552$ (IC 95%: −0,0925 a −0,0172) e $AUPRC_{comb,ft} - AUPRC_{est} = -0{,}0010$ (IC 95%: −0,0116 a 0,0106). Nas duas variantes, $\delta_{ft}$ foi negativo, com o IC inteiro abaixo de zero, e, na B1, o escore do texto não somou ao estruturado. As duas foram ao teste juntas, uma única vez cada. A B1 foi decidida depois da AUPRC da validação cruzada da variante A no treino e antes de qualquer uso do teste pelo ajuste fino.

### Interpretação

O ganho com as notas é positivo, mas o seu tamanho é incerto, já que o intervalo de $\delta$ vai de 0,015 a 0,094. No limiar, com sensibilidade próxima de 0,80 nos dois modelos, o combinado gerou 1.578 falsos positivos, contra 1.742 do estruturado, e o VPP passou de 0,139 para 0,155. Nos dois, a maior parte dos alertas seria falso positivo. A AUROC é métrica secundária aqui, mas é a principal nos estudos com notas e dados estruturados. Nela, o ganho de 0,729 para 0,767 vai na mesma direção do relatado por AMROLLAHI et al. (2020) e por WANG et al. (2022) e difere de QIN et al. (2021), em que o ClinicalBERT sem ajuste fino não trouxe ganho claro, com um valor acima e outro abaixo do modelo só numérico. A comparação não é direta, porque os outros estudos fazem predições horárias a partir da UTI, com outros desfechos e horizontes.

No modelo exploratório com ajuste fino do ClinicalBERT, as duas formas testadas ficaram abaixo do combinado sem ajuste. O $\delta_{ft}$ foi negativo nas variantes A e B1, com o IC inteiro abaixo de zero, e, na B1, o escore do texto não somou ao estruturado. A sensibilidade da B1 no teste (0,791) ficou um pouco abaixo dos 80% do treino. Isso é esperado, porque o limiar vem das predições fora da dobra do treino e não é recalculado no teste. O resultado é descritivo e não muda a conclusão da QP1.

### Ameaças à validade e limitações

Quanto à validade de conclusão, com 354 positivos no teste, a diferença foi detectada, mas a sua magnitude é imprecisa, e o intervalo não cobre a variação da divisão entre treino e teste. Quanto à validade de construto, o rótulo é uma aproximação retrospectiva da sepse, e o mascaramento do rótulo e o de antibiótico e cultura são incompletos, porque as abreviações não foram mascaradas. O resultado vale para a representação adotada, o ClinicalBERT pré-treinado com médias, e, no ajuste fino exploratório, em que as duas variantes ficaram abaixo do combinado sem ajuste, para a forma de ajuste testada. As categorias da QP2 são aproximações lexicais, sem leitura humana.

A validade interna é limitada porque o ClinicalBERT viu, no pré-treino, as notas dos pacientes do teste, sem os rótulos, e porque o código não foi revisado por outra pessoa. A validade externa se restringe a um único hospital, de 2001 a 2012, só com validação interna, numa população delimitada pelas exclusões.

Os desvios do plano estão declarados no artigo. O mascaramento foi decidido depois da busca e antes do teste, só pelas horas. A leitura humana dos casos da QP2 foi substituída pela classificação por regras. A variante B1 do ajuste fino foi acrescentada depois da AUPRC da validação cruzada da variante A no treino e antes de qualquer uso do teste pelo ajuste fino, e por isso as duas variantes são relatadas.

## Conclusão

Nesta coorte, a resposta à QP1 é que a informação extraída das notas clínicas tem valor incremental em relação aos dados estruturados na predição de HOS. A AUPRC subiu de 0,219 para 0,273, com $\delta = 0{,}054$ (IC 95%: 0,015–0,094), e $H_0$ foi rejeitada.

Na QP2, exploratória, predominam a informação clínica fora das variáveis estruturadas e a suspeita clínica documentada quando o texto corrige o modelo, e a suspeita não confirmada quando o texto introduz erro. São hipóteses sobre o tipo de informação que o texto acrescenta, não conclusões.

No ajuste fino, também exploratório, o modelo com o ClinicalBERT ajustado ficou abaixo do combinado sem ajuste nas duas formas testadas, A e B1, com $\delta_{ft} = -0{,}0668$ (IC 95%: −0,1050 a −0,0283) na A e $-0{,}0552$ (IC 95%: −0,0925 a −0,0172) na B1. O resultado é descritivo e não muda a resposta à QP1.

A principal contribuição do estudo é a avaliação do valor incremental das notas para a HOS como entidade própria, com o tempo contado da admissão hospitalar e uma única predição ao fim das primeiras 48 horas, o que não foi encontrado na literatura revisada. O estudo também contribui com um protocolo que usa o teste uma única vez, com testes automáticos de vazamento e comparação pareada, e com a caracterização, por regras, dos casos em que o texto muda a predição.

O estudo mede desempenho retrospectivo, não efetividade clínica. Significância estatística não equivale a relevância clínica, e o efeito dos alertas sobre o cuidado não foi avaliado. Com sensibilidade próxima de 0,80, a maior parte dos alertas seria falso positivo, o que pesa no uso real.

Como trabalho futuro, fica a validação externa em outras bases, como o MIMIC-IV-Note e o eICU-CRD, este analisado por WANG et al. (2022), depois de confirmar se trazem notas comparáveis. Os resultados também deixam em aberto o desempenho por faixa de horizonte, que não foi avaliado; o efeito dos alertas sobre o cuidado; outras representações das notas, além do ClinicalBERT pré-treinado com médias por nota e por paciente; e o que as notas dos casos da QP2 registram, que pede leitura humana.

## Declarações

Quanto aos itens 14, 18a, 18b e 19 do TRIPOD+AI (COLLINS et al., 2024), o estudo não teve financiamento e não há conflitos de interesse. Não houve envolvimento de pacientes nem do público. O estudo usa só dados públicos desidentificados, de acesso controlado, do MIMIC-III (JOHNSON et al., 2016a), sem contato com pacientes. Também não houve análise de equidade (*fairness*) nem de desempenho por subgrupo, e nenhuma técnica de equidade foi aplicada. Com o número de casos de HOS do estudo, 354 no teste, as estimativas por subgrupo seriam instáveis, e essa decisão foi tomada no desenho, antes dos resultados.

## Como reproduzir

Para reproduzir o estudo, é preciso ter acesso credenciado ao MIMIC-III 1.4 no PhysioNet ([link acima](#link-para-a-versão-disponibilizada-do-dataset)), com a base instalada localmente no PostgreSQL, no esquema `mimiciii`. O caderno se conecta pela variável de ambiente `MIMIC_DB_URL`, cujo padrão é `postgresql+psycopg2:///mimic`. A senha do banco, se houver, fica nessa variável, fora do repositório. O estudo foi executado com Ubuntu 26.04.1, Python 3.14.4, PostgreSQL 18.6, CPU Intel Core i7-7700HQ, 15 GiB de RAM e GPU NVIDIA GeForce GTX 1050 Ti (4 GiB), usada só no ClinicalBERT. Toda a execução é local, sem serviços de nuvem, e as saídas que o caderno grava em `data/` e `logs/` ficam fora do Git.

O repositório não traz os dados do MIMIC-III, as notas clínicas, as representações geradas a partir das notas, as predições por paciente nem as credenciais do banco, porque o termo de uso da base proíbe dar acesso aos dados a terceiros (PHYSIONET, 2026). O caderno gera as tabelas derivadas, as representações e as predições em `data/`, a partir da base de quem o executa.

O código está sob a licença MIT, no arquivo `LICENSE`. O artigo será entregue em 04/12/2026; depois disso, o PDF ficará em `artigo/artigo.pdf`. Os resultados relatados correspondem ao *commit* `e08b565`, o último que gravou saídas no caderno. Os *commits* seguintes só mudam texto, o que o `scripts/check_text_only.py` confere.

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

Os scripts só leem o schema `mimiciii`, com os dados do MIMIC-III v1.4, e gravam em `mimiciii_derived`. A seção 2.3.1 do caderno confere se a construção está completa.

A construção completa rodou em 29/10/2026, das 12:34 às 13:49 (75 min), sem erros. As 85 tabelas do script existem em `mimiciii_derived`, e nenhuma está vazia. Os passos mais lentos foram `pivoted_fio2` (36 min), `pivoted_oasis` (10 min), `pivoted_sofa` (7,5 min) e `pivoted_vital` (6,7 min). Uma execução anterior, em 26/10/2026, foi interrompida em `pivoted_fio2`, sem erro, com 31 tabelas criadas, e a de 29/10 recriou todas desde o início.

### 3. Execução do caderno

No DataSpell, ou em outra IDE com Jupyter, configure o interpretador como `.venv/bin/python`, abra `notebooks/estudo.ipynb`, reinicie o kernel e execute todas as células em ordem. Na primeira execução, a seção 2.3.15 calcula as representações das notas com o ClinicalBERT em cerca de 3 h 50 min na GPU, estimadas em 19,6 a 21,3 h só na CPU, e as grava em `data/`. As representações das notas mascaradas, usadas na análise de sensibilidade, levaram mais 3 h 33 min na GPU, e a busca de hiperparâmetros e os retreinos, cerca de 3 h 25 min de máquina. As representações das notas e a busca retomam de onde pararam.

Uma execução desde o início leva cerca de 132 h de máquina (5 a 6 dias), como estimativa somada dos tempos medidos de cada etapa. Cerca de 13 h correspondem à parte sem o ajuste fino: conceitos do mimic-code, 75 min; representações, 3 h 50 min; representações mascaradas, 3 h 33 min; busca e retreinos, 3 h 25 min; teste da hipótese, explicabilidade, curvas, classificação da QP2, estatística descritiva e teste único do ajuste fino, cerca de 1 h 7 min. Os dois ajustes finos somam cerca de 119 h, com 59 h 50 min de relógio na variante A e 59 h 4 min na B1.

Os comandos abaixo gravam o andamento em `logs/`, que fica fora do Git e, por isso, não vem com o repositório. Crie a pasta uma vez, da raiz do repositório:

```bash
mkdir -p logs
```

A execução normal, por script, roda sem GPU até antes da avaliação no teste do modelo com ajuste fino, da raiz do repositório. Ela foi executada em 19/11/2026 em 1 h 56 min, com as representações já em disco, e o log em `logs/execucao_final.out` é lido depois pelo modo de apresentação:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "## 1. Dependências" --save-outputs --no-save-from "#### 3.3.9 Modelo com ajuste fino" --stop-at "#### 3.3.14 Avaliação única no teste do modelo com ajuste fino" > logs/execucao_final.out 2>&1
```

A execução completa, por script, roda sem GPU do início ao fim do caderno, até a 3.4, com o teste único do ajuste fino e o relato, e grava as saídas em todas as células, da raiz do repositório. Ela foi executada em 03/12/2026 em 1 h 31 min, com as representações das notas e os ajustes finos já em disco, e foi a execução que gravou as saídas do *commit* dos resultados (`e08b565`). As predições do teste já gravadas não são regravadas, só conferidas:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "## 1. Dependências" --save-outputs > logs/execucao_final.out 2>&1
```

O modo de apresentação roda sem banco, sem GPU e sem internet. Ele percorre o caderno lendo do disco os modelos, as representações e as medidas gravados pela execução normal, sem refazer a predição do teste. No DataSpell, use `PRESENTATION = True` na seção 2.1. Por script, o comando roda da raiz do repositório, e `CHECKS_LOG` aponta para o log da execução normal; sem ele, vale `logs/execucao_final.out`. O modo foi testado em 21/11/2026, depois do teste único do ajuste fino, e levou 16 s, em 85 células:

```bash
CUDA_VISIBLE_DEVICES="" PRESENTATION=1 CHECKS_LOG=logs/execucao_final.out .venv/bin/python scripts/run_notebook.py --from "### 2.3" --with-data > logs/apresentacao.out 2>&1
```

Os testes rodam dentro do caderno, a cada execução. A função `check` interrompe a execução se alguma regra falhar, inclusive as sete regras de vazamento, e os casos inventados que provam cada regra ficam na seção 2.2.

No ajuste fino exploratório, os seis ajustes, as representações fora da dobra, a busca, o limiar e o retreino levaram 59 h 50 min de relógio na variante A e 59 h 4 min na B1, e o teste único das duas variantes, 18 min 58 s sem GPU. Os comandos, com as variáveis que liberam o treino (`FINETUNE=1` e `FINETUNE_B1=1`) e a trava de prazo da B1, estão no `CLAUDE.md`, seção "Comandos".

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
