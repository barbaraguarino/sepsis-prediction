# Sepsis Prediction

![Python 3.14.4](figuras/selos/python.svg) ![Jupyter](figuras/selos/jupyter.svg) ![PostgreSQL 18.6](figuras/selos/postgresql.svg) ![XGBoost](figuras/selos/xgboost.svg) ![ClinicalBERT](figuras/selos/clinicalbert.svg) ![PyTorch](figuras/selos/pytorch.svg) ![MIMIC-III 1.4](figuras/selos/mimic.svg) [![Licença MIT](figuras/selos/licenca.svg)](LICENSE)

## Introdução

Este estudo pergunta se o texto que médicos e enfermeiros escrevem no prontuário ajuda um computador a prever a sepse que começa durante a internação. O prontuário eletrônico guarda dois tipos de informação. Os dados estruturados são números e campos fixos, como a pressão arterial e os resultados dos exames de sangue. As notas clínicas são textos livres, como a evolução diária do paciente e os laudos de exames.

O estudo usa aprendizado de máquina, uma técnica em que o computador aprende padrões a partir de exemplos já conhecidos, em vez de seguir regras escritas por uma pessoa. O algoritmo escolhido é o XGBoost, que combina muitas árvores de decisão. Uma árvore de decisão é uma sequência de perguntas simples, como "a pressão está abaixo de tal valor?", que termina num palpite. Foram treinados dois modelos XGBoost. Um usa só os dados estruturados. O outro usa esses dados e também as notas clínicas. A diferença entre os dois mostra quanto o texto acrescenta.

Todo o estudo está no caderno [`notebooks/estudo.ipynb`](notebooks/estudo.ipynb), um arquivo que junta o código, as explicações e os resultados. Este texto indica a seção do caderno de onde vem cada resultado.

A sepse é uma reação grave do corpo a uma infecção. Em vez de só combater o microrganismo, o corpo passa a lesar os próprios órgãos, como o pulmão, o rim ou o fígado. Pelo consenso internacional Sepsis-3, ela é reconhecida quando um paciente com infecção suspeita sobe pelo menos 2 pontos no escore SOFA (*Sequential Organ Failure Assessment*) (SINGER et al., 2016). O SOFA dá de 0 a 4 pontos a cada um de seis sistemas do corpo: respiração, coagulação do sangue, fígado, circulação, sistema nervoso e rins. Quanto mais pontos, maior a falha.

A sepse de início hospitalar, em inglês *hospital-onset sepsis* (HOS), é a que começa mais de 48 horas depois da admissão no hospital. Ela se distingue da sepse comunitária, que o paciente já traz quando chega (GINESTRA et al., 2024).

## Motivação

A sepse mata. Mesmo uma falha pequena de órgão, no momento em que a infecção é suspeitada, já se associa a uma mortalidade no hospital acima de 10% (SINGER et al., 2016).

A HOS é mais grave que a sepse comunitária. Os pacientes com HOS têm duas vezes mais chance de precisar de ventilação mecânica, em que uma máquina ajuda o paciente a respirar, e de ir para a Unidade de Terapia Intensiva (UTI). Eles ficam internados mais que o dobro do tempo e têm duas vezes mais chance de morrer (GINESTRA et al., 2024). O custo hospitalar também é maior (PAGE; DONNELLY; WANG, 2015).

Na UTI, 48,7% dos casos de sepse com falha de órgão começam no hospital, e cerca de 52,3% desses pacientes morrem (MARKWART et al., 2020). Cada um desses valores vem com um intervalo de confiança de 95% (IC 95%), a faixa de valores compatíveis com os dados, calculada de um jeito que contém o valor verdadeiro em 95% das vezes. O primeiro vai de 38,3% a 59,3%, e o segundo, de 43,4% a 61,1%. O IC 95% acompanha todos os resultados deste texto.

A HOS também é mais difícil de reconhecer. Os sinais novos se confundem com os da doença que levou à internação, e o tratamento atrasa (GINESTRA et al., 2024).

A maioria dos modelos de predição de sepse usa só os dados estruturados, embora as notas tragam informação a mais (AMROLLAHI et al., 2020; YAN; GUSTAD; NYTRØ, 2022).

Para saber se a pergunta deste estudo já tinha resposta, foi feita uma busca sistemática, uma procura de artigos científicos com regras fixadas antes, para que outra pessoa possa repeti-la. Ela foi feita em 06/12/2026 em três bases de artigos, o PubMed, o IEEE Xplore e o arXiv, com publicações de 2016 a 2026, e relatada pelo roteiro PRISMA 2020 (PAGE et al., 2021). Dos 386 registros encontrados, 11 estudos preveem sepse com notas clínicas e foram lidos por inteiro.

Nenhum dos 11 tem a HOS como desfecho, isto é, como o evento a prever. Nenhum começa a contar o tempo na admissão no hospital e faz uma única predição ao fim das primeiras 48 horas. Nenhum compara, paciente a paciente, o modelo com notas e o modelo sem notas para ver em quem a predição muda. Os mais próximos usam o próprio MIMIC-III, a base deste estudo, mas preveem a sepse em geral, a partir da entrada na UTI ou hora a hora (AMROLLAHI et al., 2020; QIN et al., 2021; WANG et al., 2022; HAQ; KHAN; WAHLA, 2026).

A busca tem limites. Houve um só revisor, com apoio de um modelo de linguagem, e só três bases. Dos 35 estudos separados para leitura completa, 17 não estavam disponíveis por inteiro e foram avaliados só pelo resumo.

## Objetivo

O objetivo é medir quanto as notas clínicas acrescentam aos dados estruturados na predição de HOS em adultos de UTI, e entender em quais pacientes o texto muda a predição.

O objetivo foi escrito no formato GQM (*Goal-Question-Metric*), um modelo usado em pesquisa de engenharia de software que liga o objetivo às perguntas e às medidas que o respondem. Nele, o objetivo tem três partes:

- objeto, o que é estudado: os dois modelos, o só com dados estruturados e o combinado;
- ponto de vista, quem se interessa pelo resultado: o pesquisador em aprendizado de máquina aplicado à saúde;
- contexto, onde o estudo vale: adultos do MIMIC-III cuja primeira passagem pela UTI começa até 48 horas depois da admissão e que não tiveram sepse nessas 48 horas.

São duas perguntas de pesquisa, de tipos diferentes:

- QP1, confirmatória: qual é o valor incremental das notas clínicas, isto é, quanto elas acrescentam aos dados estruturados para prever HOS? Uma pergunta confirmatória tem uma hipótese escrita antes de ver os resultados e testada uma única vez, no conjunto de teste, a parte dos pacientes guardada só para a avaliação final;
- QP2, exploratória: em quais casos o texto muda a predição do modelo? Uma pergunta exploratória não tem hipótese. Ela procura padrões, que podem virar hipóteses de estudos futuros.

A medida principal da QP1 é a AUPRC, explicada em [Medidas de desempenho](#medidas-de-desempenho).

## Descrição do Dataset

### Descrição dos dados

Os dados vêm do [MIMIC-III](https://physionet.org/content/mimiciii/1.4/) (*Medical Information Mart for Intensive Care III*), versão 1.4 (JOHNSON; POLLARD; MARK, 2016b), distribuído pelo PhysioNet, um repositório público de dados de saúde para pesquisa. São dados de pacientes de UTI do Beth Israel Deaconess Medical Center, em Boston (EUA), de 2001 a 2012 (JOHNSON et al., 2016a). Os dados são desidentificados, isto é, nomes, documentos e datas reais foram retirados ou alterados para que ninguém seja reconhecido. A base traz, para os mesmos pacientes, dados estruturados e notas clínicas.

Cada paciente entra uma vez, pela internação em que passou pela UTI pela primeira vez. O relógio começa na admissão no hospital, o tempo zero ($t_0$). Os modelos olham só as primeiras 48 horas, a janela de observação, e fazem uma única predição no fim dela, em $t_0 + 48$ h. É como um plantonista que lê tudo o que aconteceu nos dois primeiros dias e então diz se o paciente corre risco de ter sepse depois.

A Figura 1 mostra quem entrou no estudo. Dos 46.520 pacientes da base, ficaram 19.840. O critério 3 usa o $\Delta t$, o tempo entre a admissão no hospital e a entrada na UTI.

![Fluxograma da coorte](figuras/fluxograma.png)

Figura 1 — Fluxograma da coorte, o grupo de pacientes do estudo. As caixas azuis mostram quantos pacientes restam, e as cinza, quantos saem em cada critério. Fonte: elaboração própria; saída do caderno (seção 2.3.8).

O rótulo é a resposta certa que o modelo tenta prever: se o paciente teve HOS depois da janela. Ele segue os critérios do Sepsis-3 (SINGER et al., 2016), aplicados como em SEYMOUR et al. (2016), em dois passos:

1. infecção suspeita: o paciente recebe um antibiótico novo e colhe uma cultura, o exame que procura o microrganismo, com a cultura até 24 h depois do antibiótico ou o antibiótico até 72 h depois da cultura;
2. falha de órgão: o SOFA sobe pelo menos 2 pontos entre 48 h antes e 24 h depois da infecção suspeita.

Na coorte final, 1.772 dos 19.840 pacientes tiveram HOS (8,93%). O tempo entre o fim da janela e o início da HOS varia de paciente para paciente, como mostra a Figura 2.

![Horizonte de predição](figuras/horizonte.png)

Figura 2 — Horizonte de predição, o tempo entre o fim da janela e o início da HOS, em faixas de 24 h, nos pacientes com HOS da coorte e do teste. Barras à esquerda são casos que começaram mais cedo. Fonte: elaboração própria; saída do caderno (seção 3.2.3).

Os dois modelos recebem as mesmas 15 variáveis estruturadas, e só o combinado recebe o texto, como mostra a Tabela 1. As variáveis seguem os seis sistemas do SOFA. O texto passa antes pelo ClinicalBERT, um modelo de linguagem, isto é, uma rede neural treinada para representar texto, neste caso com notas clínicas (ALSENTZER et al., 2019). Ele transforma cada trecho de nota em 768 números. Trechos com sentido parecido recebem números parecidos, e é assim que o XGBoost consegue usar o texto.

Tabela 1 — Entradas dos modelos, agrupadas pelos seis sistemas do SOFA (SINGER et al., 2016). Das variáveis clínicas, entra o pior valor na janela de observação.

| Grupo | Entrada | Só estruturado | Combinado |
|---|---|:---:|:---:|
| Demografia | Idade e sexo | ✓ | ✓ |
| Respiratório | PaO₂, o oxigênio no sangue das artérias; FiO₂, a fração de oxigênio no ar que o paciente respira; e ventilação mecânica | ✓ | ✓ |
| Coagulação | Plaquetas, as células que ajudam o sangue a coagular | ✓ | ✓ |
| Fígado | Bilirrubina, uma substância que se acumula quando o fígado falha | ✓ | ✓ |
| Cardiovascular | Pressão arterial média e doses de dopamina, dobutamina, epinefrina e norepinefrina, remédios que sustentam a pressão e o coração | ✓ | ✓ |
| Sistema nervoso | Escala de Coma de Glasgow, que mede o nível de consciência | ✓ | ✓ |
| Renal | Creatinina, que sobe quando o rim falha, e débito urinário, a quantidade de urina | ✓ | ✓ |
| Texto | Notas clínicas da janela, salvo o resumo de alta, pelo ClinicalBERT (ALSENTZER et al., 2019) | — | ✓ |
| **Total** | | **15** | **15 + 768 = 783** |

Fonte: elaboração própria.

### Etapas de preparação dos dados ou pré-processamento

A extração foi feita em SQL, a linguagem de consulta a bancos de dados, só para ler os dados. O resto foi feito em Python, com a biblioteca pandas, nas células do caderno. A Tabela 2 resume cada etapa e onde ela está no caderno.

Tabela 2 — Etapas de preparação dos dados.

| Etapa | O que foi feito | Seção do caderno |
|---|---|---|
| Seleção | Critérios 1 a 4 da Figura 1 | 2.3.2 |
| Idade | Em anos completos. Acima de 89 anos, a base esconde a idade, que passou a valer 90 (JOHNSON et al., 2016a) | 2.3.3 |
| Rótulo e critério 5 | Infecção suspeita e subida do SOFA hora a hora, com as regras do mimic-code, um conjunto público de consultas prontas para o MIMIC | 2.3.5 a 2.3.7 |
| Variáveis | Pior valor de cada variável na janela. Valores impossíveis viraram ausentes, e o XGBoost lida com ausentes | 2.3.9 |
| Divisão | 80% treino e 20% teste, com a mesma proporção de HOS nos dois e semente 42, o número que fixa o sorteio para que ele se repita igual | 2.3.10 |
| Notas | Só as escritas dentro da janela, nos tipos de nota presentes em pelo menos 5% dos pacientes do treino | 2.3.12 |
| Texto | Frases com "sepsis" ou "septic" removidas, para não entregar a resposta (WANG et al., 2022). Notas cortadas em blocos de até 128 *tokens*, os pedaços de palavra que o modelo lê | 2.3.13 |
| Representação | Cada bloco vira 768 números no ClinicalBERT, sem treiná-lo de novo. As médias por nota e por paciente, como em AMROLLAHI et al. (2020), estão na [Formalização matemática](#formalização-matemática) | 2.3.15 |

Fonte: elaboração própria.

Vazamento é quando o modelo recebe, sem querer, informação que entrega a resposta ou que ainda não existiria no momento da predição, como uma nota escrita depois da janela. Um modelo com vazamento parece bom no estudo e falha na prática. A cada execução, testes automáticos conferem sete regras contra vazamento, e todas passaram (seção 2.2.13).

### Link para a versão disponibilizada do dataset

O [MIMIC-III Clinical Database, versão 1.4](https://doi.org/10.13026/C2XW26) (JOHNSON; POLLARD; MARK, 2016b) está no PhysioNet (POLLARD et al., 2026). O acesso exige credenciamento, com um curso de ética em pesquisa, e a assinatura do [termo de uso](https://physionet.org/content/mimiciii/view-dua/1.4/), que proíbe repassar os dados e tentar identificar pacientes (PHYSIONET, 2026). Por isso, nenhum dado do MIMIC-III está neste repositório, e o caderno mostra só agregados, como contagens e médias, nunca um paciente.

### Limitações e possíveis vieses

Um viés é um erro sistemático, que empurra o resultado sempre para o mesmo lado.

- O critério 4 tira quem morreu ou teve alta antes de 48 h. Isso exclui os pacientes que pioram muito cedo, um viés de seleção.
- A HOS apareceu em 8,93% da coorte, acima da referência de cerca de 5,7% (MARKWART et al., 2020). O rótulo pode ser mais amplo que a sepse clínica, ou a população e a definição podem ser outras.
- No SOFA, um sistema sem medida vale 0 ponto. Isso pode inflar o rótulo e o critério 5 da Figura 1, que exclui quem teve sepse antes do fim da janela.

O hospital único e o pré-treino do ClinicalBERT estão em [Ameaças à validade e limitações](#ameaças-à-validade-e-limitações).

## Modelo de aprendizado de máquina

### Formalização matemática

Esta seção escreve em notação matemática o que os modelos fazem. Cada fórmula vem seguida de uma explicação em palavras.

Para cada paciente $i$:

- $y_i$ é o rótulo: vale 1 se ele teve HOS depois da janela e 0 se não;
- $\mathbf{x}_i \in \mathbb{R}^{15}$ é uma lista de 15 números, as variáveis estruturadas da Tabela 1;
- $\mathbf{z}_i \in \mathbb{R}^{768}$ é uma lista de 768 números, que resume o texto do paciente.

O símbolo $\mathbb{R}^{15}$ quer dizer "uma lista de 15 números reais", e uma lista assim se chama vetor. O vetor do texto é a média das notas, e cada nota é a média dos seus blocos:

$$\mathbf{z}_i = \frac{1}{|N_i|} \sum_{n \in N_i} \left( \frac{1}{|B_n|} \sum_{b \in B_n} \mathbf{h}(b) \right)$$

Nessa fórmula, $N_i$ são as notas do paciente, $B_n$ são os blocos da nota $n$, e $\mathbf{h}(b)$ são os 768 números que o ClinicalBERT dá ao bloco $b$. As barras, como em $|N_i|$, indicam quantos itens há. A conta tem dois passos:

1. dentro dos parênteses, somam-se os vetores dos blocos de uma nota e divide-se pelo número de blocos, o que dá a média da nota;
2. fora dos parênteses, somam-se as médias das notas e divide-se pelo número de notas, o que dá a média do paciente.

Assim, uma nota curta e uma nota longa pesam igual. Sem nenhuma nota, $\mathbf{z}_i$ fica ausente.

O XGBoost soma as respostas de $K$ árvores, e a função logística $\sigma$ transforma essa soma numa probabilidade de HOS entre 0 e 1:

$$\hat{p}_i = \sigma\!\left( \sum_{k=1}^{K} f_k(\mathbf{u}_i) \right), \qquad \sigma(s) = \frac{1}{1 + e^{-s}}$$

Cada $f_k$ é uma árvore, que olha o vetor de entrada $\mathbf{u}_i$ e devolve um número. A soma pode dar qualquer valor, positivo ou negativo. A função $\sigma$ espreme esse valor entre 0 e 1: soma muito negativa vira quase 0, soma 0 vira 0,5, e soma muito positiva vira quase 1. O chapéu em $\hat{p}_i$ indica que é um valor previsto.

O modelo só estruturado usa $\mathbf{u}_i = \mathbf{x}_i$. O combinado junta os dois vetores, um depois do outro, $\mathbf{u}_i = [\mathbf{x}_i; \mathbf{z}_i]$, com 783 números (QIN et al., 2021). As árvores são treinadas para reduzir a entropia cruzada binária, uma medida de erro:

$$\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log \hat{p}_i + (1 - y_i) \log (1 - \hat{p}_i) \right]$$

Para cada paciente, só uma das duas parcelas conta. Se ele teve HOS, $y_i = 1$, e o erro é $-\log \hat{p}_i$, que é pequeno quando a probabilidade prevista é alta e enorme quando ela é perto de 0. Se ele não teve, o erro é $-\log (1 - \hat{p}_i)$, pela mesma lógica. A média entre os $n$ pacientes dá o erro total. Errar com muita confiança custa caro.

O paciente recebe alerta quando $\hat{p}_i \ge \tau$, isto é, quando a probabilidade prevista passa do limiar $\tau$. O limiar é escolhido no treino. Entre os limiares que encontram pelo menos 80% dos pacientes com HOS, uma sensibilidade de pelo menos 0,80, vence o de maior F1, uma medida explicada na Tabela 5, e, em empate, o maior.

A QP1 é testada pela diferença de AUPRC entre os dois modelos, $\delta = AUPRC_{comb} - AUPRC_{est}$. A hipótese nula, $H_0$, é a de que as notas não fazem diferença. A hipótese alternativa, $H_1$, é a de que fazem, para mais ou para menos:

- $H_0$: $\delta = 0$, as notas não mudam a AUPRC;
- $H_1$: $\delta \ne 0$ (bicaudal, $\alpha = 0{,}05$).

"Bicaudal" quer dizer que uma diferença nos dois sentidos conta. O $\alpha = 0{,}05$ é a chance aceita de concluir que há diferença quando não há. $H_0$ é rejeitada se o IC 95% de $\delta$ não incluir o zero.

### Algoritmo e modelos de comparação

Os dois modelos da QP1 usam o mesmo XGBoost, para que a única diferença entre eles seja o texto. O XGBoost lida com valores ausentes sem preparo extra e foi usado por QIN et al. (2021) para juntar texto e dados estruturados. O ClinicalBERT foi treinado com notas do próprio MIMIC-III (ALSENTZER et al., 2019) e roda no computador, sem mandar texto para fora.

Os casos de HOS são poucos, cerca de 9% dos pacientes. Uma prática comum é repeti-los até igualar as classes, mas isso distorceria as probabilidades previstas, e não foi feito (COLLINS et al., 2024).

A Tabela 3 mostra todos os modelos avaliados. Só os dois primeiros respondem à QP1.

Tabela 3 — Modelos avaliados.

| Papel | Modelo | Entrada | Para que serve | Seção do caderno |
|---|---|---|---|---|
| QP1 | XGBoost só estruturado | 15 variáveis | Base da comparação | 3.1.1 a 3.2.2 |
| QP1 | XGBoost combinado | 15 variáveis e 768 números do texto, 783 entradas | Mede o ganho das notas | 3.1.1 a 3.2.2 |
| Referência | Regressão logística com regularização L2, um modelo linear simples com um freio contra o excesso de ajuste | 15 variáveis | Compara com um modelo mais simples | 3.1.1 a 3.2.2 |
| Referência clínica | qSOFA, SOFA, SIRS e NEWS2 | Sinais vitais, exames e oxigênio das 48 horas, hora a hora, cada escore com o seu corte publicado | Compara com os escores que os hospitais já usam, sem treino | 3.2.8 |
| Descritivo | Combinado com mascaramento | Notas sem os nomes de antibiótico e cultura, que fazem parte do rótulo | Verifica se o ganho vem só dessas palavras | 3.2.1 |
| Exploratório | Ajuste fino, variante A | 15 variáveis e o texto pelo ClinicalBERT ajustado à tarefa | Verifica se adaptar o ClinicalBERT ajuda | 3.3.9 a 3.3.11 |
| Exploratório | Ajuste fino, variante B1 | 15 variáveis e o texto resumido num único escore de risco, como no FBERTM de QIN et al. (2021) | Verifica se o texto ajuda como um único número | 3.3.13 |

Fonte: elaboração própria.

O ajuste fino treina de novo o ClinicalBERT com os rótulos do treino, para que ele aprenda a ler as notas pensando na HOS. Para não haver vazamento, cada paciente do treino recebe os números de um ajuste feito sem ele.

### Método de validação

Um modelo precisa ser avaliado em pacientes que ele nunca viu, como um aluno que faz a prova com questões novas, e não com as do exercício. Por isso, os pacientes foram divididos uma única vez, 80% para treino e 20% para teste, e ninguém aparece nos dois.

Dentro do treino, uma validação cruzada de 5 dobras escolheu os hiperparâmetros e o limiar, como mostra a Figura 3, em [Avaliação](#amostras-usadas-para-treinamento-validação-e-teste). O treino é dividido em 5 partes, as dobras. Em cada rodada, o modelo aprende com 4 dobras e é avaliado na quinta, e isso se repete até cada dobra ser avaliada uma vez. Tudo o que aprende com os dados foi ajustado só nas dobras de treino de cada rodada. No fim, cada modelo foi treinado de novo com todo o treino, congelado e avaliado no teste uma única vez.

O IC 95% vem de um *bootstrap*, uma técnica que estima a incerteza sorteando os dados de novo:

1. sorteiam-se de novo, com reposição, os 354 pacientes com HOS e os 3.614 sem HOS do teste, separados, para manter a proporção de HOS. Com reposição quer dizer que um paciente pode sair mais de uma vez e outro, nenhuma;
2. calcula-se a AUPRC dos dois modelos nesse sorteio e a diferença $\delta$;
3. repete-se 10.000 vezes, com a semente 42;
4. o IC 95% vai do percentil 2,5% ao 97,5% dos 10.000 valores de $\delta$, deixando de fora os 2,5% menores e os 2,5% maiores.

Os dois modelos usam os mesmos sorteios, o que torna a comparação pareada: as diferenças vêm dos modelos, e não da sorte de cada sorteio.

### Hiperparâmetros

Hiperparâmetros são escolhas de configuração que o modelo não aprende sozinho, como a profundidade das árvores. Foram testadas 50 combinações sorteadas (semente 42), as mesmas nos dois XGBoost, e venceu a de maior AUPRC média nas 5 dobras, sem uso do teste. O objetivo do XGBoost foi `binary:logistic`, a probabilidade de um sim ou não, com `tree_method="hist"`, um modo rápido de montar as árvores. O resto ficou no padrão da biblioteca. A Tabela 4 mostra o que foi buscado.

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

A medida principal é a AUPRC, a área sob a curva de precisão e revocação. A precisão é a fração dos alertas que acertam. A revocação, o mesmo que sensibilidade, é a fração dos pacientes com HOS que recebem alerta. Cada limiar dá um par de precisão e revocação, e a AUPRC resume todos os limiares num número entre 0 e 1.

Com a HOS em cerca de 9% dos pacientes, a AUPRC mostra melhor que a AUROC o desempenho nos casos raros. Um modelo que sorteia ao acaso tem AUPRC próxima da prevalência, a fração de pacientes com HOS, e não de 0,5. A Tabela 5 explica todas as medidas.

Tabela 5 — Medidas de desempenho e o que cada uma mostra.

| Medida | O que mostra | Papel |
|---|---|---|
| AUPRC | Área sob a curva que cruza, em todos os limiares, a precisão e a revocação | Principal |
| AUROC | Área sob a curva ROC, que cruza a sensibilidade e a taxa de falsos positivos em todos os limiares | Secundária |
| Sensibilidade, ou revocação | Fração dos pacientes com HOS que recebem alerta | Secundária, no limiar |
| Especificidade | Fração dos pacientes sem HOS que não recebem alerta | Secundária, no limiar |
| Precisão, ou valor preditivo positivo (VPP) | Fração dos alertas que acertam | Secundária, no limiar |
| F1 | Média harmônica da precisão e da sensibilidade, uma média que fica baixa se uma das duas for baixa | Secundária, no limiar |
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

Já no treino, antes de qualquer uso do teste, o combinado ficou à frente do só estruturado, como mostra a Tabela 7 (seção 3.1.1). O valor depois do ± é o desvio-padrão, que mostra quanto a AUPRC variou de uma dobra para outra.

Tabela 7 — AUPRC na validação cruzada, em média ± desvio-padrão nas 5 dobras, da combinação escolhida em cada modelo.

| Modelo | Combinação escolhida | AUPRC |
|---|---|---|
| XGBoost só estruturado | 37 | 0,231 ± 0,024 |
| XGBoost combinado | 5 | 0,306 ± 0,022 |
| Regressão logística | `C` = 0,01 | 0,186 ± 0,011 |

Fonte: elaboração própria; saída do caderno (seção 3.1.1).

A Figura 4 mostra o erro dos dois XGBoost caindo a cada árvore nas 5 rodadas, e a Figura 5, o treino final com todo o treino (seção 3.1.2). Essas curvas servem para ver se o modelo decorou o treino. Se o erro no treino continua caindo e o erro na validação sobe, o modelo está se ajustando demais aos pacientes que já viu. Depois, os modelos foram congelados com SHA-256, uma impressão digital que muda se o arquivo mudar.

![Perda por árvore na validação cruzada](figuras/perda_validacao_cruzada.png)

Figura 4 — Erro por árvore dos dois XGBoost na validação cruzada, no treino, em azul, e na validação, em laranja. Quando a curva laranja para de cair, novas árvores já não ajudam em pacientes novos. Fonte: elaboração própria; saída do caderno (seção 3.1.1).

![Perda no retreino final](figuras/perda_retreino.png)

Figura 5 — Erro por árvore no treino final dos dois XGBoost, com todo o treino. Cada curva termina no número de árvores escolhido. Fonte: elaboração própria; saída do caderno (seção 3.1.2).

### Resultados no teste e hipótese da QP1

O modelo com as notas foi melhor que o modelo só com dados estruturados. A AUPRC subiu de 0,219 para 0,273, como mostra a Figura 6.

A diferença foi de 0,0542, com IC 95% de 0,0149 a 0,0935 e valor-p de 0,0076. O valor-p é a chance de ver uma diferença assim, ou maior, se as notas não fizessem diferença nenhuma. O intervalo não inclui o zero, então a hipótese nula foi rejeitada (seção 3.2.4): os dados indicam que as notas ajudam. O ganho existe, mas o seu tamanho é incerto, porque o valor verdadeiro pode estar em qualquer ponto do intervalo.

![AUPRC no teste por modelo](figuras/auprc_teste.png)

Figura 6 — AUPRC de cada modelo e de cada escore clínico no teste. O ponto é o valor, e a linha é o IC 95%. Quanto mais à direita, melhor. A linha tracejada é o acaso. Fonte: elaboração própria; saída do caderno (seções 3.2.8 e 3.4).

Os dois modelos ainda erram muito. No limiar escolhido, os dois avisaram cerca de 80% dos pacientes com HOS. O combinado encontrou 289 dos 354 pacientes com HOS e deu 1.578 alarmes falsos. O só estruturado encontrou 281 e deu 1.742 alarmes falsos. Nos dois, a maior parte dos alertas seria falsa.

A Tabela 8 traz as medidas gerais de todos os modelos, e a Tabela 9, as medidas no limiar. A regressão logística, o modelo de referência mais simples, ficou abaixo dos dois XGBoost. Os escores clínicos estão na seção seguinte.

Tabela 8 — Métricas sem limiar no teste.

| Modelo | AUPRC (IC 95%) | AUROC (IC 95%) | *Brier Score* (IC 95%) |
|---|---|---|---|
| XGBoost só estruturado | 0,219 (0,191–0,257) | 0,729 (0,702–0,756) | 0,076 (0,075–0,078) |
| XGBoost combinado | 0,273 (0,237–0,318) | 0,767 (0,741–0,792) | 0,075 (0,072–0,077) |
| Combinado com mascaramento de antibiótico e cultura (descritivo) | 0,271 (0,234–0,316) | 0,761 (0,736–0,786) | 0,075 (0,073–0,077) |
| Regressão logística (referência) | 0,181 (0,157–0,217) | 0,681 (0,652–0,709) | 0,078 (0,077–0,079) |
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
| Ajuste fino, variante A (exploratório) | 0,0724 | 0,808 (0,766–0,847) | 0,465 (0,449–0,481) | 0,129 (0,122–0,135) | 0,222 (0,211–0,233) | 0,495 (0,480–0,510) | 286 / 1.934 / 68 / 1.680 |
| Ajuste fino, variante B1 (exploratório) | 0,0664 | 0,791 (0,749–0,833) | 0,516 (0,500–0,532) | 0,138 (0,130–0,145) | 0,235 (0,222–0,247) | 0,541 (0,525–0,556) | 280 / 1.748 / 74 / 1.866 |

VP, FP, FN e VN: verdadeiros positivos, falsos positivos, falsos negativos e verdadeiros negativos. Fonte: elaboração própria; saída do caderno (seções 3.2.2 e 3.4).

![Curvas de precisão–revocação e ROC](figuras/curvas_pr_roc.png)

Figura 7 — Curvas de precisão–revocação e ROC no teste. Curva mais alta, ou mais perto do canto superior esquerdo, é melhor. O ponto marca o limiar de cada modelo. Fonte: elaboração própria; saída do caderno (seção 3.2.5).

![Curvas de calibração](figuras/calibracao.png)

Figura 8 — Calibração no teste: o risco previsto contra o observado. Sobre a diagonal, o risco previsto acerta. Fonte: elaboração própria; saída do caderno (seção 3.2.6).

### Escores clínicos usados nos hospitais

Os hospitais já usam escores simples para reconhecer pacientes graves. Cada escore soma pontos por sinais alterados, como a respiração rápida ou a pressão baixa, e dispara um alarme quando passa de um corte. Esta análise compara quatro deles com os modelos, como referência clínica:

- qSOFA (*quick SOFA*), com alarme a partir de 2 pontos (SEYMOUR et al., 2016);
- SOFA, com alarme a partir de 2 pontos (SINGER et al., 2016);
- SIRS (*Systemic Inflammatory Response Syndrome*), com alarme a partir de 2 critérios (SINGER et al., 2016);
- NEWS2 (*National Early Warning Score 2*), com alarme a partir de 5 pontos (ROYAL COLLEGE OF PHYSICIANS, 2017).

Os escores foram calculados hora a hora nas 48 horas da janela, como na prática. Cada medida vale até a próxima, e um sinal que nunca foi medido conta 0 ponto. O paciente recebe alarme se alguma hora atingir o corte. A comparação é descritiva, sem teste de hipótese (seção 3.2.8).

Os quatro escores separaram mal os pacientes com e sem HOS, como mostra a Tabela 10. A maior AUPRC foi a do SOFA, 0,161, abaixo das AUPRC dos dois XGBoost na Tabela 8. As do qSOFA, do SIRS e do NEWS2 ficaram perto da prevalência de HOS no teste, 8,92%, que é a AUPRC do acaso.

Tabela 10 — Escores clínicos no teste, cada um no seu corte.

| Escore (corte) | AUPRC | AUROC | Sensibilidade | Especificidade | VPP |
|---|---|---|---|---|---|
| qSOFA (≥ 2) | 0,099 (0,092–0,110) | 0,536 (0,507–0,564) | 0,511 (0,460–0,562) | 0,550 (0,534–0,566) | 0,100 (0,090–0,110) |
| SOFA (≥ 2) | 0,161 (0,140–0,189) | 0,659 (0,629–0,687) | 0,859 (0,822–0,895) | 0,303 (0,288–0,318) | 0,108 (0,103–0,112) |
| SIRS (≥ 2) | 0,107 (0,099–0,118) | 0,575 (0,545–0,604) | 0,867 (0,831–0,901) | 0,203 (0,191–0,216) | 0,096 (0,093–0,100) |
| NEWS2 (≥ 5) | 0,113 (0,102–0,131) | 0,565 (0,534–0,597) | 0,929 (0,901–0,955) | 0,109 (0,099–0,119) | 0,093 (0,090–0,095) |

Nas medidas sem limiar, cada paciente entra com o maior escore das 48 horas. Fonte: elaboração própria; saída do caderno (seção 3.2.8).

Um escore e um modelo só podem ser comparados de forma justa se encontrarem a mesma quantidade de pacientes com HOS. Por isso, para cada escore, cada XGBoost recebeu um limiar escolhido no treino que alcança pelo menos a sensibilidade do escore. Com a sensibilidade igualada, vence quem dá menos alarmes falsos, isto é, alertas em pacientes que não tiveram HOS.

Na mesma sensibilidade, os dois XGBoost deram menos alarmes falsos que cada escore, como mostra a Tabela 11. No SOFA, por exemplo, o escore deu 2.519 alarmes falsos, e o combinado, 1.680, cerca de 840 a menos. Mesmo assim, em todos os casos, a maior parte dos alertas continua falsa.

Tabela 11 — Alarmes falsos na mesma sensibilidade, no teste, com 3.968 pacientes, dos quais 354 com HOS e 3.614 sem HOS.

| Escore | Alarme (limiar) | Sensibilidade | Alarmes falsos | Diferença em relação ao escore |
|---|---|---|---|---|
| qSOFA | qSOFA (≥ 2) | 0,511 (0,460–0,562) | 1.627 (1.569 a 1.685) | — |
| | XGBoost só estruturado (0,1091) | 0,559 (0,506–0,610) | 796 (747 a 845) | −831 (−901 a −762) |
| | XGBoost combinado (0,0806) | 0,537 (0,486–0,588) | 604 (560 a 649) | −1.023 (−1.092 a −953) |
| SOFA | SOFA (≥ 2) | 0,859 (0,822–0,895) | 2.519 (2.466 a 2.572) | — |
| | XGBoost só estruturado (0,0601) | 0,794 (0,751–0,836) | 1.803 (1.745 a 1.863) | −716 (−777 a −652) |
| | XGBoost combinado (0,0315) | 0,816 (0,777–0,856) | 1.680 (1.623 a 1.738) | −839 (−907 a −769) |
| SIRS | SIRS (≥ 2) | 0,867 (0,831–0,901) | 2.879 (2.832 a 2.925) | — |
| | XGBoost só estruturado (0,0483) | 0,862 (0,825–0,895) | 2.260 (2.203 a 2.317) | −619 (−684 a −553) |
| | XGBoost combinado (0,0242) | 0,887 (0,853–0,918) | 2.094 (2.038 a 2.152) | −785 (−852 a −715) |
| NEWS2 | NEWS2 (≥ 5) | 0,929 (0,901–0,955) | 3.221 (3.184 a 3.258) | — |
| | XGBoost só estruturado (0,0360) | 0,946 (0,921–0,969) | 2.750 (2.701 a 2.800) | −471 (−525 a −416) |
| | XGBoost combinado (0,0164) | 0,955 (0,932–0,975) | 2.666 (2.615 a 2.717) | −555 (−614 a −497) |

Diferença negativa: o modelo deu menos alarmes falsos que o escore. A sensibilidade no teste difere um pouco entre o escore e os modelos, porque o limiar veio do treino. Fonte: elaboração própria; saída do caderno (seção 3.2.8).

Esse resultado não mostra que os modelos sejam melhores que os escores na prática. Os escores foram feitos para outros usos, como reconhecer a piora clínica em geral, e não para prever a HOS 48 horas depois da admissão. Aqui eles foram calculados a partir dos registros da base, e não à beira do leito. Alguns sinais faltaram muito, como os bastões, um tipo de glóbulo branco jovem usado no SIRS, sem medida em 96,4% dos pacientes do teste (seção 3.2.3). O SOFA também tem uma vantagem própria, porque o rótulo do estudo é feito com a subida do próprio SOFA.

### Análises descritivas e exploratórias

Estas análises ajudam a entender o resultado, mas não decidem a hipótese. A Tabela 12 reúne as diferenças de AUPRC.

Tabela 12 — Diferenças de AUPRC no teste. Valores acima de zero favorecem o primeiro modelo da comparação.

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

- Os nomes de antibiótico e de cultura nas notas poderiam entregar o rótulo, que depende deles. No mascaramento, essas palavras foram escondidas, e o ganho quase não mudou. Ele não vem só dessas palavras.
- Só com os pacientes que entraram na UTI até 24 h depois da admissão, o ganho continuou.
- Com o ajuste fino, as duas variantes ficaram abaixo do combinado sem ajuste. A B1 ficou praticamente igual ao só estruturado.

Duas medidas mostram o que pesa em cada modelo. O SHAP mede quanto cada entrada empurra a previsão para cima ou para baixo (Figura 9, seção 3.3.3). A permutação mede quanto a AUPRC cai quando uma entrada é embaralhada (Figura 10, seção 3.3.4). Nas duas, o texto foi de longe a entrada mais importante do combinado. O SHAP médio do texto foi de 1,128, contra 0,188 da PaO₂, e embaralhar o texto derrubou a AUPRC em 0,143, contra 0,018 da PaO₂. Isso descreve o modelo, e não a causa da doença.

![Importância pelo SHAP](figuras/shap_barras.png)

Figura 9 — Importância de cada entrada pelo SHAP no teste, nos dois XGBoost e na regressão logística. Barra maior, mais peso na previsão. Fonte: elaboração própria; saída do caderno (seção 3.3.3).

![Importância por permutação](figuras/permutacao.png)

Figura 10 — Queda da AUPRC no teste ao embaralhar cada entrada, em média de 5 repetições, nos dois XGBoost. Barra maior, mais peso. Fonte: elaboração própria; saída do caderno (seção 3.3.4).

Na QP2, os dois XGBoost discordaram em 1.060 dos 3.968 pacientes do teste, ou seja, um deu alerta e o outro não. Em 30 desses casos, sorteados, a nota que mais mudou a predição foi classificada por regras de palavras, sem ninguém ler o texto (seções 3.3.6 a 3.3.8). Quando o texto acertou, apareceram mais a informação clínica fora das variáveis estruturadas (< 10) e a suspeita clínica documentada (< 10). Quando o texto errou, predominou a suspeita não confirmada, com a contagem omitida (complemento < 10). Para proteger os pacientes, contagens de 1 a 9 aparecem como "< 10", e uma contagem que permitiria deduzir outra abaixo de 10 também é omitida.

Para ver quais palavras do texto mais pesaram nessas discordâncias, o SHAP foi aplicado palavra por palavra (LUNDBERG; LEE, 2017). A análise é exploratória e usa o XGBoost combinado já congelado. Em cada paciente, ela olha só a nota decisiva, a que mais mudou a predição. Cada palavra é escondida de vez em quando, e o método mede quanto a previsão muda sem ela. O mesmo vale para expressões de 2 ou 3 palavras seguidas. O resultado de cada termo é a média entre os pacientes em que ele aparece, numa escala em que valor positivo empurra a previsão para a HOS e negativo, contra.

As 1.060 discordâncias se dividem em duas direções. Em "texto corrige", o combinado acertou e o só estruturado errou. Em "texto introduz erro", foi o contrário. Têm nota decisiva 616 pacientes em "texto corrige" e 420 em "texto introduz erro". Os outros 24, de "texto introduz erro", não têm e ficaram fora (seção 3.3.17). Para proteger os pacientes, só entram termos presentes em pelo menos 10 pacientes da direção, e nenhum trecho de nota é mostrado.

A Figura 11 mostra os 15 termos de maior peso em cada sentido, e as Tabelas 13 e 14, os 5 primeiros, com a tradução. Nenhum desses 20 termos de cada tabela corresponde a uma das 15 variáveis estruturadas.

![SHAP por palavra nas discordâncias do teste](figuras/shap_palavras.png)

Figura 11 — Palavras e expressões da nota decisiva com maior SHAP médio, nas discordâncias do teste, por direção. Vermelho empurra para a HOS, e azul, contra. Entre parênteses, o número de pacientes. Contorno preto marca o termo que corresponde a uma variável estruturada. Fonte: elaboração própria; saída do caderno (seção 3.3.18).

Tabela 13 — "Texto corrige", 616 pacientes: palavras e expressões de maior média, 5 em cada sentido.

| Tipo | Termo | Tradução | Média | Pacientes |
|---|---|---|---|---|
| Palavra | comparison | comparação | +0,0364 | 68 |
| Palavra | consider | considerar | +0,0353 | 16 |
| Palavra | clinical | clínico | +0,0194 | 35 |
| Palavra | poor | ruim | +0,0183 | 23 |
| Palavra | correlation | correlação | +0,0181 | 26 |
| Palavra | ecg | eletrocardiograma | −0,1752 | 39 |
| Palavra | nonspecific | inespecífico | −0,1636 | 17 |
| Palavra | diffuse | difuso | −0,0510 | 14 |
| Palavra | st | ST, um trecho do eletrocardiograma | −0,0462 | 103 |
| Palavra | abnormalities | anormalidades | −0,0329 | 59 |
| Expressão | since previous tracing | desde o traçado anterior | +0,0684 | 16 |
| Expressão | for comparison | para comparação | +0,0597 | 40 |
| Expressão | monitor resp status | monitorar o estado respiratório | +0,0509 | 10 |
| Expressão | clinical correlation is | a correlação clínica é | +0,0491 | 23 |
| Expressão | clinical correlation | correlação clínica | +0,0437 | 25 |
| Expressão | normal ecg | eletrocardiograma normal | −0,4112 | 15 |
| Expressão | normal sinus rhythm | ritmo sinusal normal, o ritmo normal do coração | −0,2567 | 10 |
| Expressão | normal sinus | sinusal normal | −0,1774 | 10 |
| Expressão | t changes | alterações da onda T do eletrocardiograma | −0,1376 | 10 |
| Expressão | specific st | ST específico | −0,0831 | 12 |

Média do SHAP em log-odds do modelo combinado, a escala da soma das árvores, antes da função $\sigma$ da [Formalização matemática](#formalização-matemática). Positivo empurra para a HOS, e negativo, contra. Fonte: elaboração própria; saída do caderno (seção 3.3.18).

Tabela 14 — "Texto introduz erro", 420 pacientes: palavras e expressões de maior média, 5 em cada sentido.

| Tipo | Termo | Tradução | Média | Pacientes |
|---|---|---|---|---|
| Palavra | tachycardia | taquicardia, o coração acelerado | +0,0588 | 21 |
| Palavra | addendum | adendo | +0,0568 | 10 |
| Palavra | tracing | traçado do exame | +0,0485 | 57 |
| Palavra | ventricular | ventricular | +0,0465 | 46 |
| Palavra | intraventricular | intraventricular | +0,0427 | 12 |
| Palavra | artifact | artefato, uma interferência no exame | −0,0340 | 11 |
| Palavra | st | ST, um trecho do eletrocardiograma | −0,0258 | 36 |
| Palavra | followup | acompanhamento | −0,0177 | 10 |
| Palavra | cabg | sigla da cirurgia de ponte de safena | −0,0177 | 13 |
| Palavra | abnormality | anormalidade | −0,0093 | 19 |
| Expressão | available for comparison | disponível para comparação | +0,0995 | 27 |
| Expressão | tracing available for | traçado disponível para | +0,0822 | 21 |
| Expressão | for comparison | para comparação | +0,0767 | 36 |
| Expressão | sinus tachycardia | taquicardia sinusal | +0,0710 | 15 |
| Expressão | myocardial infarction | infarto do miocárdio | +0,0685 | 13 |
| Expressão | st segment | segmento ST | −0,0522 | 10 |
| Expressão | no previous | nenhum anterior | −0,0224 | 28 |
| Expressão | t wave changes | alterações da onda T | −0,0197 | 14 |
| Expressão | wave changes | alterações da onda | −0,0101 | 14 |
| Expressão | no pneumothorax | sem pneumotórax, sem ar fora do pulmão | −0,0063 | 18 |

Média do SHAP em log-odds do modelo combinado. Fonte: elaboração própria; saída do caderno (seção 3.3.18).

Boa parte desses termos vem do vocabulário de laudos e do formato do documento, e não de achados clínicos. Quando o texto corrige, os termos que mais puxam contra a HOS vêm de laudos de eletrocardiograma, como "normal ecg". Quando o texto introduz erro, os que mais puxam para a HOS são expressões de comparação com exames anteriores, como "available for comparison", comuns em laudos.

O tipo da nota decisiva vai no mesmo sentido, como mostra a Tabela 15. O laudo de radiologia foi a nota decisiva em 43,1% dos casos em que o texto introduz erro, contra 8,4% dos casos em que corrige (seção 3.3.19). Essa contagem foi feita depois de ver os resultados e é só descritiva.

Tabela 15 — Tipo da nota decisiva, por direção da discordância, só nos pacientes com nota decisiva.

| Tipo de nota no MIMIC-III | Texto corrige (616) | % | Texto introduz erro (420) | % |
|---|---|---|---|---|
| *Radiology*, laudo de radiologia | 52 | 8,4% | 181 | 43,1% |
| *Nursing/other*, enfermagem e outras | 255 | 41,4% | 120 | 28,6% |
| *ECG*, laudo de eletrocardiograma | 146 | 23,7% | 62 | 14,8% |
| *Echo*, laudo de ecocardiograma | 93 | 15,1% | 20 | 4,8% |
| *Nursing*, enfermagem | 52 | 8,4% | 23 | 5,5% |
| *Physician*, nota médica | omitido (complemento < 10) | — | omitido (complemento < 10) | — |
| outras | < 10 | — | < 10 | — |

Tipos com menos de 10 notas em alguma direção foram juntados em "outras". Fonte: elaboração própria; saída do caderno (seção 3.3.19).

Juntos, os dois resultados sugerem que o texto pesa mais pelo tipo de nota do que pelo conteúdo clínico. Uma explicação possível, não testada, é que a presença de um laudo na janela diga ao modelo que um exame foi pedido, mais do que o que o laudo encontrou. As palavras descrevem o que o modelo aprendeu, e não sinais clínicos da HOS.

### Interpretação

Na AUROC, a medida mais usada nos outros estudos com notas, o ganho foi de 0,729 para 0,767. Isso vai na mesma direção de AMROLLAHI et al. (2020) e de WANG et al. (2022) e difere de QIN et al. (2021), em que o ClinicalBERT sem ajuste fino não trouxe ganho claro. A comparação não é direta, porque esses estudos preveem hora a hora a partir da entrada na UTI, com outros desfechos.

A sensibilidade da B1 no teste, 0,791, ficou um pouco abaixo de 0,80. Isso é esperado, porque o limiar foi escolhido no treino e não foi recalculado no teste.

### Ameaças à validade e limitações

Ameaças à validade são os motivos pelos quais um resultado pode estar errado ou não valer em outro lugar. A Tabela 16 as separa em quatro tipos. As de conclusão vêm da estatística. As de construto aparecem quando o que foi medido pode não ser exatamente o que se queria medir. As internas surgem quando outra causa pode explicar o resultado. As externas indicam que o resultado pode não valer fora deste estudo.

Tabela 16 — Ameaças à validade.

| Validade | Ameaça |
|---|---|
| Conclusão | Com 354 pacientes com HOS no teste, o ganho foi detectado, mas o seu tamanho é impreciso. O IC não cobre a variação que outra divisão entre treino e teste traria |
| Construto | O rótulo aproxima a sepse a partir do prontuário. A remoção de "sepsis", "septic" e dos nomes de antibiótico e cultura não pegou as abreviações. O resultado vale para o ClinicalBERT com médias e para o ajuste fino testado. As categorias da QP2 vêm de palavras, sem leitura humana. Os escores clínicos foram calculados a partir dos registros, e não à beira do leito, e podem ficar diferentes do que a equipe calcularia. O SHAP por palavra mostra associações aprendidas pelo modelo, só na nota decisiva, e não causas clínicas |
| Interna | O ClinicalBERT viu no pré-treino as notas dos pacientes do teste, sem os rótulos (ALSENTZER et al., 2019). O código não foi revisado por outra pessoa |
| Externa | Um só hospital, de 2001 a 2012, só com validação interna. O resultado pode não valer em outro hospital ou época. As notas vêm de um único hospital acadêmico, com o seu jeito de documentar. Na prática, as notas podem faltar, vir incompletas ou ser escritas de outro jeito, e o ganho do texto e as palavras que mais pesam podem não se repetir. Se o peso do texto depende do tipo de nota, como sugerem as Tabelas 13 a 15, isso vale ainda mais |

Fonte: elaboração própria.

## Conclusão

- QP1: as notas clínicas melhoraram a predição de HOS. A AUPRC subiu de 0,219 para 0,273, com $\delta = 0{,}0542$ (IC 95%: 0,0149–0,0935), e $H_0$ foi rejeitada.
- QP2: quando o texto acerta, aparecem mais a informação clínica fora das variáveis estruturadas e a suspeita clínica documentada. Quando erra, aparece a suspeita não confirmada. Esses padrões são hipóteses para estudos futuros.
- Ajuste fino: as duas variantes ficaram abaixo do combinado sem ajuste, sem mudar a resposta à QP1.
- Escores clínicos: os quatro escores separaram mal os pacientes com e sem HOS. Na mesma sensibilidade, os dois XGBoost deram menos alarmes falsos que cada escore. A comparação é descritiva.
- Palavras: os termos que mais pesaram nas discordâncias vêm, em boa parte, de laudos e do formato das notas, e o laudo de radiologia concentrou os casos em que o texto introduz erro. Parte do ganho do texto pode vir do tipo de nota, e não do conteúdo clínico.

A principal contribuição é medir o ganho das notas para a HOS, com o tempo contado da admissão no hospital e uma única predição ao fim das primeiras 48 horas, o que não foi encontrado na busca sistemática. O estudo também deixa um protocolo que usa o teste uma única vez, com testes automáticos de vazamento e comparação pareada.

O estudo mede o desempenho em dados de pacientes que já passaram pelo hospital, e não o efeito do alerta no cuidado de pacientes reais. Para encontrar cerca de 80% dos pacientes com HOS, os modelos dariam muitos alertas, e a maior parte seria falsa, o que pesa no uso real.

Ficam como trabalho futuro:

- validar em outras bases, isto é, testar os modelos em pacientes de outros hospitais, como os do MIMIC-IV-Note e do eICU-CRD, este analisado por WANG et al. (2022), se trouxerem notas comparáveis;
- medir o desempenho por faixa de horizonte e o efeito dos alertas no cuidado;
- testar outras formas de representar as notas, além do ClinicalBERT com médias;
- ler as notas dos casos da QP2;
- rever a escolha dos tipos de nota usando só o treino, sem nova leitura do teste.

### Declarações

O TRIPOD+AI é uma lista de itens que um estudo de modelo de predição na saúde deve relatar (COLLINS et al., 2024). Quanto aos itens 14, 18a, 18b e 19:

- o estudo não teve financiamento, e não há conflitos de interesse;
- não houve envolvimento de pacientes nem do público;
- os dados são desidentificados, de acesso controlado, do MIMIC-III (JOHNSON et al., 2016a), sem contato com pacientes;
- não houve análise de equidade (*fairness*), que confere se o modelo erra mais em algum grupo, como mulheres ou idosos, nem análise por subgrupo. Com 354 casos de HOS no teste, as estimativas seriam instáveis, e essa decisão foi tomada antes dos resultados.

## Como reproduzir

Esta seção é para quem quer refazer o estudo no próprio computador e supõe alguma prática com a linha de comando. Para reproduzir o estudo, é preciso ter acesso credenciado ao MIMIC-III 1.4 no PhysioNet ([link acima](#link-para-a-versão-disponibilizada-do-dataset)), instalado num PostgreSQL local, um sistema gratuito de banco de dados, no esquema `mimiciii`. O caderno se conecta pela variável de ambiente `MIMIC_DB_URL`, cujo padrão é `postgresql+psycopg2:///mimic`, e a senha do banco, se houver, fica nessa variável. O estudo rodou com Ubuntu 26.04.1, Python 3.14.4, PostgreSQL 18.6, CPU Intel Core i7-7700HQ, 15 GiB de RAM e GPU NVIDIA GeForce GTX 1050 Ti (4 GiB), usada só no ClinicalBERT, tudo local, sem serviços de nuvem.

O caderno gera os dados, as representações das notas e as predições em `data/`, e o andamento fica em `logs/`, as duas pastas fora do Git. As credenciais do banco também ficam fora do repositório.

O código está sob a licença MIT, no arquivo `LICENSE`. O PDF do artigo ficará em `artigo/artigo.pdf` depois da entrega. Os resultados relatados correspondem ao *commit* `e08b565`, o último que gravou saídas no caderno. Os *commits* seguintes só mudam texto, o que o `scripts/check_text_only.py` confere.

### 1. Ambiente virtual e bibliotecas

Um ambiente virtual é uma pasta com as bibliotecas do projeto, separada do resto do computador. Os comandos abaixo rodam da raiz do repositório. As versões estão fixadas em `requirements.txt`, e o XGBoost vem do pacote `xgboost-cpu`.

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

No DataSpell, ou em outra IDE com Jupyter, configure o interpretador como `.venv/bin/python`, abra `notebooks/estudo.ipynb`, reinicie o kernel e execute todas as células em ordem. As representações das notas e a busca retomam de onde pararam. A Tabela 17 resume os tempos medidos de cada etapa. Somados, dão uma estimativa de cerca de 132 h de máquina, de 5 a 6 dias, para uma execução desde o início.

Tabela 17 — Tempos de máquina medidos por etapa.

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

LUNDBERG, S. M.; LEE, S.-I. A unified approach to interpreting model predictions. In: GUYON, I. et al. (ed.). *Advances in Neural Information Processing Systems 30 (NIPS 2017)*. Long Beach: Curran Associates, 2017. Disponível em: https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html.

MARKWART, R. et al. Epidemiology and burden of sepsis acquired in hospitals and intensive care units: a systematic review and meta-analysis. *Intensive Care Medicine*, v. 46, n. 8, p. 1536-1551, ago. 2020. DOI: 10.1007/s00134-020-06106-2.

PAGE, D. B.; DONNELLY, J. P.; WANG, H. E. Community-, healthcare-, and hospital-acquired severe sepsis hospitalizations in the University HealthSystem Consortium. *Critical Care Medicine*, v. 43, n. 9, p. 1945-1951, set. 2015. DOI: 10.1097/CCM.0000000000001164.

PAGE, M. J. et al. The PRISMA 2020 statement: an updated guideline for reporting systematic reviews. *BMJ*, v. 372, n71, mar. 2021. DOI: 10.1136/bmj.n71.

PHYSIONET. *PhysioNet Credentialed Health Data Use Agreement 1.5.0*. PhysioNet, 2026. Disponível em: https://physionet.org/content/mimiciii/view-dua/1.4/. Acesso em: 21 nov. 2026.

POLLARD, T. et al. PhysioNet as a global platform for biomedical research. *Nature Health*, v. 1, n. 8, p. 792-795, ago. 2026. DOI: 10.1038/s44360-026-00096-z.

QIN, F. et al. *Improving early sepsis prediction with multi modal learning*. 2021. arXiv:2107.11094.

RHEE, C. et al. Epidemiology of hospital-onset versus community-onset sepsis in U.S. hospitals and association with mortality: a retrospective analysis using electronic clinical data. *Critical Care Medicine*, v. 47, n. 9, p. 1169-1176, set. 2019. DOI: 10.1097/CCM.0000000000003817.

ROYAL COLLEGE OF PHYSICIANS. *National Early Warning Score (NEWS) 2*: standardising the assessment of acute-illness severity in the NHS. Updated report of a working party. London: RCP, dez. 2017. ISBN 978-1-86016-682-2.

SEYMOUR, C. W. et al. Assessment of clinical criteria for sepsis: for the Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*, v. 315, n. 8, p. 762-774, fev. 2016. DOI: 10.1001/jama.2016.0288.

SINGER, M. et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*, v. 315, n. 8, p. 801-810, fev. 2016. DOI: 10.1001/jama.2016.0287.

WANG, Y. et al. *Integrating physiological time series and clinical notes with transformer for early prediction of sepsis*. 2022. arXiv:2203.14469.

YAN, M. Y.; GUSTAD, L. T.; NYTRØ, Ø. Sepsis prediction, early detection, and identification using clinical text for machine learning: a systematic review. *Journal of the American Medical Informatics Association*, v. 29, n. 3, p. 559-575, mar. 2022. DOI: 10.1093/jamia/ocab236.
