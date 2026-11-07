# Notas de implementação

Divergências e detalhes entre o Planejamento do Estudo e o código, com data, o quê e por quê.

## 29/10/2026: coorte (tarefa 5.4)

- **Cálculo da idade.** A idade é contada em anos completos entre `DOB` e `ADMITTIME` (`AGE()` do PostgreSQL), como diz a §11. O conceito `icustay_detail` do mimic-code calcula de outro jeito: subtrai só os anos de `DOB` e de `INTIME`, então quem ainda não fez aniversário naquele ano fica com um ano a mais. Por isso não se usou a tabela pronta. O efeito aparece só perto do limite de 18 anos.
- **Desempate da primeira passagem pela UTI.** Se duas passagens do mesmo paciente tiverem o mesmo `INTIME`, vale a de menor `ICUSTAY_ID`. A §11 não trata disso; o desempate só garante um resultado determinístico.
- **Critério 5 fora de `sql/cohort.sql`.** A exclusão por sepse iniciada na janela depende do rótulo e será aplicada na tarefa 5.5. A ordem dos critérios segue a §11, que manda aplicar esse critério por último.

## 29/10/2026: conceitos do mimic-code (tarefa 5.3)

- **Sem arquivo `.env`.** A §16 do Planejamento prevê as credenciais do banco num `.env`. O PostgreSQL local autentica pelo usuário do sistema operacional (conexão por socket), então não há credencial a guardar. `src/db.py` aceita outro banco pela variável de ambiente `MIMIC_DB_URL`; se um dia houver senha, ela vai nessa variável (ou num `.env`), nunca no código.

## 29/10/2026: catálogos do rótulo (tarefa 5.5)

- **Tipo de prescrição.** A tabela `abx_prescriptions_list` do mimic-code guarda só os nomes dos medicamentos. O filtro de tipo de prescrição usado na montagem dela (`drug_type` principal ou aditivo) é aplicado de novo nas consultas do rótulo, porque ligar as prescrições só pelo nome traria de volta os outros tipos. As vias ocular, otológica e tópica, que o script também exclui, já ficam de fora pela lista de vias.
- **Combinações em dose fixa** (amoxicilina-clavulanato, ampicilina-sulbactam, piperacilina-tazobactam, sulfametoxazol-trimetoprima, ticarcilina-clavulanato) contam como um agente próprio na regra do antibiótico novo, separado de cada componente. A §13 define "mesmo agente" como o mesmo princípio ativo e não trata de combinações.
- **Via retal (`PR`) excluída.** A §13 define a via enteral como "pela boca ou por sonda"; a via retal não está nessa definição. Marcada como dúvida no CSV.
- **Nomes que indicam uso local** (por exemplo, "Vancomycin Antibiotic Lock", "Vancomycin Enema", "Amikacin Inhalation") não são excluídos pelo nome: a §13 faz a seleção pela via (`ROUTE`), e o nome só define o agente.

## 29/10/2026: episódios de infecção suspeita (tarefa 5.5)

- **"Em uso" por qualquer via.** Na regra do antibiótico novo, uma prescrição anterior do mesmo princípio ativo conta como "em uso" mesmo por via excluída (por exemplo, inalatória), pela leitura literal da §13 ("independentemente da via"). Decisão da autora em 29/10/2026; é a leitura mais conservadora (menos antibióticos novos).
- **`ENDDATE` anterior a `STARTDATE`.** 1.723 das 207.154 prescrições de antibiótico (tipos principal e aditivo) têm data de fim antes da de início. Ficam em uso só no dia do início, como as prescrições sem `ENDDATE` (§13). Decisão da autora em 29/10/2026.
- **Limites das janelas de pareamento.** "Em até 24 h" e "em até 72 h" incluem o limite (≤). Antibiótico e cultura no mesmo horário contam como "antibiótico primeiro".
- **Episódio por início.** Pares diferentes com o mesmo $t^{inf}$ formam um único episódio; ele é "considerado" quando ao menos um desses pares cumpre a condição do passo 2 da §10.

## 29/10/2026: SOFA horário, grade de horas (tarefa 5.5)

- **Grade só nas janelas de avaliação.** A §13 fala em SOFA horário "ao longo de toda a internação"; a grade cobre só as horas que alguma janela de avaliação usa (de $t^{inf} - 48$ h a $t^{inf} + 24$ h). O rótulo usa só essas horas, então o resultado é o mesmo, com cerca de 1,9 milhão de horas em vez da internação inteira. Decisão da autora em 29/10/2026.
- **Horas ancoradas na admissão.** A hora `hr` vai de $t_0 + hr$ a $t_0 + hr + 1$ h, com $t_0$ = `ADMITTIME` (o `pivoted_sofa` ancora na entrada da UTI). Uma hora pertence à janela quando o seu fim cai dentro dela, limites incluídos. Horas que começam depois da alta ou do óbito não entram.
- **Horas fora da UTI.** 53,9% das horas da grade caem fora de uma permanência na UTI. Nessas horas o MIMIC-III quase não tem sinais vitais, Glasgow, débito urinário nem vasopressores, e o SOFA depende dos exames de laboratório. A ameaça já está na §15 (C2: componente sem medida recebe 0, sobretudo antes da UTI); o valor de 53,9% vai para a Operação do Estudo.

## 29/10/2026: SOFA horário, componentes (tarefa 5.5)

- **Exatamente 24 h (A-91).** Cada registro vai para o balde da hora em que caiu (contada a partir da admissão); a hora da grade junta 24 baldes, de `hour_end − 24 h` a `hour_end`. O `pivoted_sofa` usa 25 linhas horárias (`ROWS BETWEEN 24 PRECEDING AND 0 FOLLOWING`). Decisão da autora em 29/10/2026.
- **Vasopressores (A-92).** Vale a maior dose ativa em qualquer momento das 24 h; o `pivoted_sofa` usa a dose no instante do fim de cada hora. A diferença só aparece em infusões de menos de 1 h que não atravessam o fim de nenhuma hora.
- **Ventilação mecânica.** O horário da gasometria é comparado aos intervalos de ventilação de todas as passagens pela UTI da internação, não só da passagem em que a gasometria foi registrada.
- **Desempenho.** A primeira versão passou de 22 min por falta de índice nas tabelas temporárias; com índices, a consulta leva cerca de 40 s, com o mesmo resultado.
- **Cobertura.** Proporção de horas da grade com pelo menos um registro: plaquetas 65%, creatinina 65%, PAM 49%, Glasgow 48%, débito urinário de 24 h 31%, bilirrubina 26%, PaO₂/FiO₂ com ventilação 22% e sem ventilação 6%, norepinefrina 6%.

## 29/10/2026: SOFA horário, pontuação (tarefa 5.5)

- **Cortes copiados do `pivoted_sofa`.** Cada sistema virou uma função SQL (`sepsis.sofa_*`) com os mesmos `CASE`, na mesma ordem, para poder ser testada sem dados de pacientes. O teste `tests/sofa_score_cases.sql` confere 56 casos inventados nos limites de cada corte; todos passaram.
- **Primeiro teste em `tests/`.** É uma consulta SQL rodada pelo notebook, sem biblioteca nova. Os testes automatizados das regras críticas previstos na §13 (uma linha por paciente, nenhum paciente em treino e teste, nenhuma entrada depois da predição, nenhuma nota fora da janela) ainda faltam; a ferramenta (por exemplo, pytest) é decisão pendente.
- **Horas com SOFA 0.** 45,0% das horas da grade têm SOFA total 0; mediana 1 e percentil 95 de 8. A proporção de horas com medida vai de 25% (respiratório, fígado) a 66% (rim), o que reforça a ameaça C2 da §15.

## 29/10/2026: subida do SOFA, rótulo e critério 5 (tarefas 5.4 e 5.5)

- **"Menor valor da janela" lido como "menor valor até aquela hora".** Cada hora é comparada com o menor SOFA das horas anteriores da mesma janela de avaliação (§10, passo 3). A leitura literal, o menor valor da janela inteira seguido de um valor posterior, perderia a subida que acontece antes do ponto mais baixo. Decisão da autora em 29/10/2026 (abordagem A).
- **Primeira hora da janela.** Não tem hora anterior para comparar; um valor alto nela é medida da janela e conta como disfunção preexistente, não como subida.
- **"Valor registrado depois da janela de observação" aplicado à hora.** Para o rótulo, a hora com a subida precisa começar em $t_0 + 48$ h ou depois ($hr \ge 48$). O SOFA dessa hora usa o pior valor das 24 h anteriores e pode carregar medidas de antes de $t_0 + 48$ h. A versão exata exigiria um segundo SOFA só com medidas posteriores à janela. Decisão da autora em 29/10/2026 (opção 2A).
- **Teste.** `tests/sofa_rise_cases.sql` confere 13 sequências de SOFA inventadas; todas passaram.
- **Contagens.** Coorte com os critérios 1 a 4: 29.773 pacientes; o critério 5 exclui 9.933 (33,4%), dos quais 2.781 também teriam HOS; coorte final: 19.840 pacientes, 1.772 com HOS (8,93%). Intervalo entre $t_0 + 48$ h e o início da HOS: mediana de 55,8 h (quartis 21,3 h e 118,0 h). Os números vão para a Operação do Estudo.

## 29/10/2026: variáveis estruturadas e divisão treino/teste (tarefa 5.6)

- **Limites da janela.** Um registro entra quando o horário fica em $[t_0, t_0 + 48$ h$)$: $t_0$ entra, o momento da predição não. Intervalos (ventilação, infusões) entram pela sobreposição com a janela; a ventilação que começa exatamente em $t_0 + 48$ h não conta.
- **FiO₂ do par.** É a mesma usada na razão do `pivoted_bg_art`: a da gasometria ou, na falta dela, a do prontuário das 4 h anteriores. Empate na menor razão: vale a gasometria mais antiga, só para ser determinístico. As linhas do `pivoted_bg_art` sempre têm PaO₂, então, sem par completo, a "maior FiO₂ separada" (§13) fica ausente: 14,3% dos pacientes do treino têm PaO₂ sem FiO₂. A FiO₂ do prontuário sem gasometria não é usada.
- **Débito urinário sem registro.** Uma soma de 24 h com as horas inteiras na UTI, mas sem nenhum registro de urina, fica sem medida, como no rótulo; não vale 0.
- **Vasopressores com duas regras.** Na variável, conta a infusão que se sobrepõe à janela por pelo menos 1 h (§13); no rótulo, vale a maior dose ativa em qualquer momento (A-92). As duas regras estão no Planejamento; aqui só fica registrado que são diferentes.
- **Colunas do qSOFA.** A frequência respiratória máxima e a PAS mínima ficam em `sepsis.features`, mas não são entradas dos modelos (§10). Decisão da autora em 29/10/2026.
- **Divisão treino/teste.** `train_test_split` do scikit-learn (`test_size=0.2`, `stratify=y`, `random_state=42`), sobre os pacientes ordenados por `subject_id`, porque o SQL não garante a ordem das linhas. A §12 não diz qual função usar; o `numpy.random.default_rng(42)` da §13 é o do *bootstrap*. Resultado: 15.872 pacientes no treino (1.418 com HOS, 8,93%) e 3.968 no teste (354, 8,92%). Feita nesta tarefa porque o rótulo já existe (§12). Decisão da autora em 29/10/2026.
- **Teste.** `tests/features_setup.sql` monta 3 pacientes inventados no schema `features_test`; o notebook roda o próprio `sql/features.sql` trocando os schemas (parâmetro `schema_map` de `run_sql_file`), e `tests/features_cases.sql` confere 36 valores: todos passaram. Trocar "antes de $t_0 + 48$ h" por "até $t_0 + 48$ h" faz o teste falhar, como deve. Cobre a regra crítica "nenhuma entrada depois do momento da predição" da §13 para as variáveis estruturadas.
- **Contagens (só treino).** Proporção de pacientes sem registro na janela: bilirrubina 65,8%, FiO₂ 56,6%, PaO₂ 42,3%, débito urinário 24,9%, Glasgow 2,9%, PAM 2,5%, plaquetas 1,7%, creatinina 1,5%. Com alguma infusão: norepinefrina 3,7%, epinefrina 2,8%, dopamina 2,7%, dobutamina 1,0%. Ventilação mecânica na janela: 43,5%. Os números vão para a Operação do Estudo.

## 29/10/2026: notas clínicas, seleção, preparo e estimativa de tempo (tarefa 5.7, parte 1)

- **Bibliotecas e modelo.** `torch==2.15.0+cpu`, do índice oficial do PyTorch para CPU (a versão padrão do PyPI traria CUDA, sem uso aqui), e `transformers==5.22.0`, do PyPI; o `requirements.txt` ganhou a linha `--extra-index-url` desse índice. O modelo foi baixado do Hugging Face (`emilyalsentzer/Bio_ClinicalBERT`, revisão da §13), só `config.json`, `vocab.txt` e `pytorch_model.bin`, para `data/models/Bio_ClinicalBERT/` (fora do Git); o SHA-256 do arquivo de pesos é conferido no notebook contra o publicado. Essa revisão não tem `safetensors`; o `torch` atual carrega o `.bin` só com os pesos. O Hugging Face não informa a licença do modelo.
- **Disponibilidade sem `STORETIME`.** "Fim do dia em que foi registrada" é lido como `CHARTDATE` + 1 dia, à meia-noite; a nota sem `STORETIME` registrada no segundo dia da janela fica fora. 82.773 das 180.337 notas da janela não têm `STORETIME`.
- **Maiúsculas no tokenizador.** O *checkpoint* não traz `tokenizer_config.json`, e o padrão do BERT converteria tudo para minúsculas, mas o vocabulário diferencia maiúsculas (28.996 *tokens*, 8.368 com letra maiúscula). O tokenizador é carregado com `do_lower_case=False`. A §13 diz só "tokenizador do próprio *checkpoint*". Decisão da autora em 29/10/2026.
- **Token dos marcadores.** Os marcadores de desidentificação (`[**...**]`) viram `[** **]`, que mantém a forma vista no pré-treino sem o conteúdo. A expressão regular reconhece os 848.549 marcadores da janela, o mesmo número de aberturas `[**`: o padrão que a §13 manda confirmar está confirmado. Decisão da autora em 29/10/2026.
- **Mascaramento do rótulo.** "sepsis" e "septic" são procurados em qualquer caixa e também dentro de outras palavras ("urosepsis", "septicemia"), que é a extensão às variações prevista na §13. 50 notas ficam sem texto depois do preparo e não geram vetor.
- **Categorias com espaço no nome.** No MIMIC-III, `'Physician '`, `'Respiratory '` e `'Case Management '` terminam com um espaço; os nomes são mantidos como estão.
- **Estimativa de tempo (§13).** 180.337 notas de 19.567 pacientes; B = 860.796 blocos (mediana de 4 por nota, quartis 2 e 6). Em 200 notas do treino (`default_rng(42)`, 956 blocos, lotes de 32, 4 *threads*), o tempo médio foi de 0,082 a 0,089 s por bloco em duas execuções, ou seja, T ≈ 19,6 a 21,3 h. Fica abaixo de 48 h: a contingência dos 4 primeiros blocos não é acionada. Os números vão para a Operação do Estudo.
- **Teste.** `tests/notes_setup.sql` e `tests/notes_cases.sql` rodam `sql/notes.sql` sobre 11 notas inventadas; todas ficam do lado certo da janela. Trocar "antes de $t_0 + 48$ h" por "até", ou tirar o dia a mais das notas sem `STORETIME`, faz o teste falhar. Cobre a regra crítica "nenhuma nota fora da janela de observação" da §13.
- **Aviso ao carregar o modelo.** Os pesos `cls.predictions.*` e `cls.seq_relationship.*` não são usados: são as cabeças das tarefas do pré-treino, e o estudo usa só o corpo do modelo.

## 07/11/2026: PyTorch com CUDA e tempo do ClinicalBERT na GPU (tarefas A6 e 5.7)

- **Placa e versões.** GeForce GTX 1050 Ti (4.096 MiB, arquitetura Pascal, *compute capability* 6.1), driver NVIDIA 580.178.04. `torch==2.14.1+cu126`, do índice oficial do PyTorch para CUDA 12.6 (`--extra-index-url` trocado no `requirements.txt`), com as bibliotecas da NVIDIA do PyPI; substitui o `torch==2.15.0+cpu`. A 2.15 não tem mais pacote com suporte a Pascal; a 2.14.1 com CUDA 12.6 tem, e há pacote para o Python 3.14. A lista de arquiteturas do pacote traz `sm_60`, e não `sm_61`: os binários de sm_60 rodam na placa (mesma geração), e `torch.cuda.is_available()` e um teste de multiplicação de matrizes na GPU funcionaram. O XGBoost continua na CPU (`xgboost-cpu`).
- **Tempo na GPU.** Mesmas 200 notas do treino da parte 1 (`default_rng(42)`, 956 blocos), mesmo preparo, lotes de 32, primeiro lote descartado; o tempo de cada lote inclui montar os tensores e esperar a GPU terminar (`torch.cuda.synchronize()`). Em duas execuções: 0,0154 s por bloco, T ≈ 3,7 h para os B = 860.796 blocos, contra 0,082 a 0,089 s por bloco e T ≈ 19,6 a 21,3 h na CPU (≈ 5,5 vezes mais rápido). Pico de memória da GPU: 566 MiB. Medição feita fora do caderno, com um script descartável; a parte 2 não foi executada.
- **CPU × GPU.** Nos primeiros 128 blocos da amostra, a maior diferença absoluta entre os vetores calculados na CPU e na GPU, com o mesmo `torch==2.14.1+cu126`, foi de 5,5 × 10⁻⁶ (média de 5,0 × 10⁻⁷), para valores de até 11,4 em módulo; a menor similaridade de cosseno foi 0,9999998. A diferença vem só da ordem das somas em ponto flutuante.

## 07/11/2026: teste das predições com e sem `eval_set` (pendência da A2)

- **Resultado.** Com `xgboost-cpu==3.4.1`, numa amostra de 1.000 pacientes do treino (`default_rng(42)`, 90 com HOS), dividida 80/20 só para o teste, as 15 entradas do modelo estruturado e 3 combinações de hiperparâmetros sorteadas como na §13 (`default_rng(42)`, de 680 a 797 árvores, `subsample` e `colsample_bytree` abaixo de 1), as probabilidades previstas com `eval_set` só de treino e com treino e validação são **idênticas bit a bit** às sem `eval_set` (`np.array_equal`; diferença máxima 0). `evals_result()` guarda uma perda por árvore em cada conjunto. Teste feito fora do caderno, com um script descartável; o teste definitivo entra no caderno junto com a modelagem (§13).

## 07/11/2026: estimativa de memória do SOFA horário em pandas (tarefa A6)

- **Medida, não só conta.** As fontes do SOFA foram carregadas em pandas como a extração em SQL vai entregá-las (registros brutos das internações da grade, com os nulos de cada medida já filtrados): grade 1.900.254 horas de 14.734 internações (58 MiB); `pivoted_vital` 2.495.190 linhas (76 MiB), `pivoted_uo` 1.514.572 (46 MiB), `pivoted_gcs` 677.373 (21 MiB), `pivoted_lab` 261.315 (10 MiB), `pivoted_bg_art` 147.996 (3 MiB), infusões de vasopressores 98.974 (10 MiB). A série horária densa por internação (da primeira hora da grade − 24 h até a última, para a janela de 24 h), com 14 colunas, tem 2.810.061 linhas (311 MiB), e a janela móvel de 24 h por internação gera outra tabela do mesmo tamanho (316 MiB). Pico de memória do processo: 1,4 GiB, abaixo do limite de 15 GiB: não é preciso processar por lotes de pacientes. Na hora da medida, a máquina tinha cerca de 6 GiB disponíveis, por causa dos outros programas abertos.

## 07/11/2026: caderno único, parte 1: extração da coorte e idade (tarefa A6)

- **Consultas dentro das células.** As consultas de extração ficam escritas nas células do caderno, como texto, e não em arquivos novos de `sql/`. Decisão da autora em 07/11/2026; a documentação é atualizada por ela à parte. A consulta da coorte é exibida na saída da célula, para que os critérios 1 a 4 fiquem visíveis (A-103).
- **Só leitura.** As consultas novas são `SELECT`: nada é gravado no banco. As tabelas antigas do schema `sepsis`, feitas pela versão em SQL de 29/10/2026, ficam como gabarito da conferência paciente a paciente e saem do caderno depois dela, com o SQL de limpeza, `src/` e `tests/`.
- **Critério 2 no SQL, idade em pandas.** O SQL filtra a idade ≥ 18 por `AGE()` do PostgreSQL, sem teto (§13: os critérios 1 a 4 em SQL); o pandas recalcula a idade em anos completos pelo calendário e aplica o teto de 90 a quem tem 300 anos ou mais (§13). Quem nasceu em 29/02 faz aniversário em 01/03 nos anos não bissextos, como no `AGE()`. Teste: 0 pacientes com idade diferente entre pandas e SQL, entre os 38.508 adultos.
- **Testes no caderno.** Função `check` em Python simples (§13), que interrompe a execução se alguma regra falhar e mostra só a contagem. Na parte 1: idade e teto com datas inventadas (inclusive 29/02), uma linha por paciente e critérios 2 a 4 cumpridos por todos.
- **Conferência.** 29.773 pacientes nas duas versões, nenhum só de um lado, e a mesma internação, a mesma passagem pela UTI e a mesma idade para todos. Fluxograma: 46.520 pacientes no MIMIC-III; saem 44 no critério 1, 7.968 no 2, 5.325 no 3 e 3.410 no 4; 1.543 dos 29.773 têm idade desidentificada (90). Δt > 24 h em 19,95% dos adultos, como na exploração. A linha do critério 5 é preenchida na parte 4.

## 07/11/2026: caderno único, parte 2: catálogos e episódios de infecção suspeita (tarefa A6)

- **Catálogos lidos em pandas.** Os três CSVs de `sql/catalogs/` são lidos direto pelo caderno (`read_catalog`), sem carregá-los no banco. O lugar dos arquivos é decidido na parte 7, quando o SQL antigo sair.
- **Fronteira SQL × pandas.** A consulta extrai as prescrições dos medicamentos da lista do mimic-code (`abx_prescriptions_list`) e as coletas de microbiologia, nas internações da coorte (ligação por `hadm_id`, §13). Filtro de tipo de prescrição, vias, princípio ativo, regra do "em uso", pareamento e carimbos ficam em pandas. Todas as datas de prescrição dessas internações estão à meia-noite, então a comparação de `ENDDATE` com `STARTDATE` dá o mesmo resultado por data ou por horário.
- **Contagens dos catálogos só na coorte.** Decisão da autora em 07/11/2026: prescrições de antibiótico (principal ou aditivo) 108.317, das quais 108.013 por via sistêmica; coletas de cultura (internação, horário, tipo) 186.307, das quais 160.996 válidas. As contagens da base inteira, de 29/10/2026, continuam na Operação do Estudo.
- **Teste com dados inventados.** Duas internações e 10 prescrições cobrem a regra do "em uso" (fim em $d-2$, fim antes de $d-2$, outra via, fim antes do início, sem fim), o tipo de prescrição e a via vazia; 7 coletas cobrem o mesmo horário (antibiótico primeiro), os limites de 24 h e 72 h, a amostra excluída, a coleta sem horário, o início exatamente em $t_0 + 48$ h e a cultura depois do óbito.
- **Conferência.** 66.791 episódios de 14.734 pacientes nas duas versões, nenhum só de um lado, e os mesmos carimbos: 34.395 episódios considerados (6.955 pacientes) e 32.373 que começam antes do fim da janela (12.144 pacientes).

## 07/11/2026: caderno único, parte 3: SOFA horário (tarefa A6)

- **Série horária densa.** Em vez de juntar cada hora da grade com os seus 24 baldes (como fazia o SQL, o que multiplicaria as linhas por 24), cada internação vira uma série com uma linha por hora, da primeira hora da grade − 23 até a última, e uma janela móvel de 24 linhas dá o pior valor. Como a série começa 23 horas antes da primeira hora da grade, a janela de uma hora da grade nunca atravessa outra internação. Decisão da autora em 07/11/2026 (abordagem A).
- **Soma de urina sem registro.** No pandas, a soma de um grupo sem nenhum valor dá 0; a urina é somada só com registros, e a janela de 24 h sem registro fica sem medida, como no SQL e na §13.
- **Filtros em pandas.** As consultas só extraem as linhas das internações da grade (ou das suas passagens pela UTI); os filtros de valor ausente, a regra de infusão com fim depois do início e a ligação das medidas de UTI à internação ficam em pandas.
- **Testes.** Uma internação inventada confere a janela de exatamente 24 h (registro menos de 1 minuto antes do início da janela fica fora), a gasometria com e sem ventilação nos limites do intervalo, a infusão de menos de 1 h e a urina só com 24 h inteiras na UTI; os 56 casos de limite de `tests/sofa_score_cases.sql` foram refeitos em Python. Todos passaram.
- **Conferência.** 1.900.254 horas de 14.734 pacientes nas duas versões, nenhuma só de um lado, e 0 diferenças em cada um dos 12 componentes (a urina com tolerância de 10⁻⁹), nas 6 notas e no SOFA total. Horas fora da UTI: 53,88%. Pico de memória do processo, com as tabelas antigas carregadas para a conferência: 3,4 GiB.

## 07/11/2026: caderno único, parte 4: subida do SOFA, critério 5 e rótulo (tarefa A6)

- **Subida em pandas.** O "menor SOFA das horas anteriores" é o mínimo acumulado da janela, deslocado de uma hora, dentro de cada episódio; a regra é a mesma de 29/10/2026 (abordagem A, opção 2A). As horas da janela de cada episódio seguem a regra da grade, e as horas que começam depois da alta ou do óbito não existem no SOFA horário.
- **Fluxograma no fim da coorte.** A célula do fluxograma passou para depois do critério 5 e mostra, para cada critério de 1 a 5, quantos pacientes saem e quantos restam (pedido da autora em 07/11/2026). Saem 44, 7.968, 5.325, 3.410 e 9.933; restam 19.840. Na coorte final, 856 pacientes têm idade desidentificada (90).
- **Testes.** As 13 sequências inventadas de `tests/sofa_rise_cases.sql` foram refeitas em Python; todas passaram. O caderno também confere uma linha por paciente na coorte final e que nenhuma HOS começa antes de $t_0 + 48$ h.
- **Conferência (ameaça I5).** 66.768 episódios avaliados (considerados ou iniciados antes do fim da janela) nas duas versões, nenhum só de um lado, e as mesmas duas marcações de subida. Coorte final: 19.840 pacientes nas duas versões, 1.772 com HOS (8,93%), nenhum só de um lado, e o mesmo rótulo e o mesmo início da HOS para todos. Critério 5: 9.933 excluídos, 2.781 dos quais também teriam HOS. Intervalo entre $t_0 + 48$ h e o início da HOS: mínimo 0,0 h, quartis 21,3 h e 118,0 h, mediana 55,8 h.

## 07/11/2026: caderno único, parte 5: variáveis estruturadas e divisão treino/teste (tarefa A6)

- **Mesmas regras de 29/10/2026, em pandas.** Janela $[t_0, t_0 + 48$ h$)$, par PaO₂/FiO₂ com a menor razão (empate: a gasometria mais antiga), sobreposição de pelo menos 1 h nas infusões, soma de urina de 24 h só com as 24 h inteiras na UTI e sem registro = sem medida. A consulta só extrai as linhas das internações da coorte final (ou das suas passagens pela UTI) e o sexo de `PATIENTS`; filtros de janela e agregações ficam em pandas.
- **Divisão.** `train_test_split(test_size=0.2, stratify=y, random_state=42)` sobre os pacientes ordenados por `subject_id`, agora no caderno, sem gravar tabela no banco.
- **Teste.** Os 3 pacientes inventados de `tests/features_setup.sql`, com 34 valores conferidos (17 colunas × 2 pacientes) mais a contagem de linhas, refeitos em Python: todos passaram.
- **Conferência.** 19.840 pacientes nas duas versões, nenhum só de um lado e 0 valores diferentes em todas as colunas (a urina com tolerância de 10⁻⁹); divisão idêntica a `sepsis.split` para todos os pacientes: 15.872 no treino (1.418 com HOS) e 3.968 no teste (354). As distribuições do treino são as de 29/10/2026.

## 07/11/2026: caderno único, parte 6: notas clínicas na janela (tarefa A6)

- **Só metadados no SQL.** A consulta extrai a lista das notas das internações da coorte final (`ROW_ID`, datas, categoria e `ISERROR`), sem o texto; exclusões, momento de disponibilidade e janela ficam em pandas (`notes_in_window`). O texto é lido pelo `ROW_ID`, aos poucos e só na memória, quando é preciso contar os blocos ou medir o tempo.
- **Funções no caderno.** O preparo do texto, o tokenizador, a divisão em blocos, o modelo e a conferência do SHA-256, antes em `src/notes.py`, passaram para a seção 2.2, sem mudança de regra.
- **GPU quando houver.** A estimativa de tempo (§13) roda o ClinicalBERT na GPU quando ela existe e, caso contrário, na CPU; a saída mostra qual foi usada. Decisão da autora em 07/11/2026. Nesta execução: GeForce GTX 1050 Ti, 0,0154 s por bloco, T ≈ 3,7 h (2,3 h com a contingência dos 4 primeiros blocos, que não é acionada).
- **Testes.** As 11 notas inventadas de `tests/notes_setup.sql` refeitas em Python (entram exatamente as notas 1, 3, 5, 9 e 10) e o preparo de um texto inventado: passaram.
- **Conferência.** 180.337 notas de 19.567 pacientes nas duas versões, nenhuma só de um lado, e o mesmo paciente, a mesma categoria e o mesmo momento de disponibilidade em todas; B = 860.796 blocos, 50 notas vazias e 848.549 marcadores, como em 29/10/2026.
- **Caderno completo.** O caderno já não usa `src/`, os arquivos SQL de limpeza nem `tests/`: roda do início ao fim em cerca de 3 min e 15 s, com pico de memória de 3,4 GiB, e as 6 conferências dão 0 diferenças. Os títulos finais seguem a §28 (2.4 e 3.1 a 3.4, a preencher).

## 07/11/2026: caderno único, parte 7: retirada da versão em SQL (tarefa A6)

- **O que saiu.** Depois das 6 conferências paciente a paciente sem nenhuma diferença, saíram do repositório os arquivos SQL de limpeza (`sql/cohort.sql`, `suspected_infection.sql`, `sofa_grid.sql`, `sofa_components.sql`, `sofa_score.sql`, `label.sql`, `features.sql` e `notes.sql`), o `src/` (`db.py`, `notes.py`, `split.py`) e o `tests/` (6 arquivos SQL de teste, refeitos em Python no caderno). As células "Conferência A6 (temporária)" também saíram do caderno; os resultados delas ficam nestas notas e na Operação do Estudo.
- **Catálogos.** Os três CSVs passaram de `sql/catalogs/` para `catalogs/`, na raiz. `sql/` fica só com a cópia local do mimic-code, ignorada pelo Git.
- **Banco.** As tabelas do schema `sepsis` feitas pela versão em SQL continuam no banco local, mas o caderno não as usa mais: ele roda do início ao fim só com o MIMIC-III e o `mimiciii_derived`, em cerca de 3 min, com pico de memória de 3,3 GiB. Apagar o schema é decisão da autora, à parte.
