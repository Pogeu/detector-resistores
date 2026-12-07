# YOLO26 ajustado para o corpo dos resistores

O YOLO26 é a família padrão da linha atual em notebooks. O [notebook 46](46_usar_yolo26.ipynb) usa o modelo ajustado para corpos e Cist, aplica supressão de caixas sobrepostas e, se ele não detectar nenhuma caixa na imagem, recorre ao YOLO26 treinado no Samu. Essa regra é exploratória: foi escolhida após analisar os resultados abaixo e pode ignorar peças quando o primeiro modelo detecta somente parte delas. Ela ainda não foi validada em fotografias independentes com múltiplos resistores.

## Treinamento

O [notebook 43](43_yolo26_corpo.ipynb) parte do YOLO26n previamente treinado no Samu, o dataset principal da proposta, e o ajusta com caixas de corpo do export jbhepner/Barrettotte. Foram usadas 30 épocas, resolução 640, lote 8 e RTX 5060 da pedrogpu. O modelo resultante tem SHA-256 `1003f6908e30e8f547706ca04e69042be2d6f50504d7f3e175009de9723b2686`.

O ajuste contém 541 imagens de corpo para treino e 40 para validação, além de 250 e 80 imagens do Samu com rótulo vazio, respectivamente. Como caixas Samu podem incluir terminais e as jbhepner marcam o corpo, não foram misturados os rótulos positivos dos dois protocolos. Os rótulos vazios usados como negativos podem estar incompletos.

O teste de corpo tem 51 imagens e 53 objetos anotados. Grupos derivados dos nomes das fotos de teste ficaram fora do treino e validação; grupos de treino e validação também foram separados, e bytes iguais entre partições foram excluídos. Um nome de grupo não garante independência de peça, cena ou outros treinamentos prévios. Foram excluídas 1.721 imagens com grupo presente no teste e 43 sem caixa de corpo; não se presumiu que fossem negativos.

## Localização de corpo

No [notebook 45](45_yolo26_corpo_contagem.ipynb), avaliamos os 51 itens de teste com a mesma biblioteca. O YOLO11 geral aparece somente como referência histórica; não é o padrão da linha atual.

| Detector | mAP@0,50 de corpo | mAP@0,50:0,95 de corpo |
|---|---:|---:|
| YOLO26 Samu, antes do ajuste | 3,75% | 0,92% |
| YOLO26 ajustado para corpo | **92,08%** | **59,31%** |
| YOLO11 geral, referência | 72,46% | 35,59% |

Essas caixas medem o corpo: o resultado anterior no Samu usava outro protocolo de anotação e não deve ser comparado diretamente por IoU. O teste tem somente imagens positivas, amostra pequena e grupos separados apenas por nomes; não demonstra robustez geral.

## Contagem no Samu

O teste Samu tem 1.478 imagens: 489 com resistor anotado e 989 com rótulo vazio. Contagem exata compara quantidades a confiança 0,25 e não comprova localização nem valor.

| Detector ou regra | Acerto nas 489 imagens positivas | Acerto nas 989 sem anotação |
|---|---:|---:|
| YOLO26 Samu | 453/489 (92,64%) | 981/989 |
| YOLO26 ajustado para corpo | 1/489 (0,20%) | 985/989 |
| Corpo com reserva Samu | 453/489 (92,64%) | 978/989 |

Entre as 27 imagens Samu com mais de um resistor anotado, a regra com reserva acertou a contagem em **6/27**. Os dados Samu não fornecem valores de resistência, portanto não foi validada a leitura individual nessas cenas. O ajuste para corpos apresentou perda grave de capacidade no domínio Samu; usá-lo sozinho como detector geral seria inadequado.

## Leitura nos conjuntos complementares

O [notebook 44](44_yolo26_corpo_leitura.ipynb) aplica o mesmo segmentador de faixas e confiança 0,25 às mesmas 164 imagens do experimento anterior. Há 59 imagens do Resistor Color Coding, 49 do jbhepner e 56 do Cist; todas têm uma anotação elegível. Em Resistor Color Coding, caixas inconsistentes entre corpo e terminais impedem pontuar localização por IoU. Os valores são referências dos datasets, não medições físicas.

| Detector + segmentador | Valores corretos, original | Valores corretos, CLAHE |
|---|---:|---:|
| YOLO26 Samu | 0/164 | 2/164 |
| YOLO26 corpo | 50/164 | 57/164 |
| YOLO11 geral, referência | 51/164 | 52/164 |

Separando por conjunto, o YOLO26 corpo acertou **32/49** no jbhepner com imagem original, incluindo localização do corpo com IoU ≥ 0,5 e valor correto. No Cist ele não produziu detecção em nenhuma das 56 imagens; no Resistor Color Coding acertou 18/59 valores na imagem original e 26/59 com CLAHE, sem medição de IoU. As imagens Cist foram excluídas do ajuste de corpo, mas pode existir sobreposição com treinamentos anteriores, inclusive do segmentador. Os conjuntos já foram usados na escolha da abordagem, de modo que não constituem validação independente da solução final.

O [notebook 47](47_combinacao_yolo26.ipynb) combina as previsões existentes: no Samu, a regra teve contagem correta em 453/489 imagens positivas e 978/989 com rótulo vazio; nas 164 imagens complementares, a contagem foi exata em 111, com 50 valores corretos na imagem original ou 57 com CLAHE. A escolha da regra foi informada pelos próprios testes, e o número de valores corretos no Resistor Color Coding não garante localização correta. Os CSVs por imagem estão em [resultados/yolo26-corpo](resultados/yolo26-corpo/).

## Segundo ajuste: corpos pequenos e supressão de duplicatas

O [notebook 48](48_yolo26_corpo_cist.ipynb) realizou mais 30 épocas, partindo do primeiro peso de corpo e acrescentando 1.167 imagens anotadas de treino e 113 de validação Cist; imagens de teste Cist ficaram fora do ajuste. Foram descartados 394 rótulos vazios de treino/validação, pois podem conter peças. As classes de valor foram convertidas em uma classe de corpo. O ajuste manteve os dados de treino e validação jbhepner e os negativos Samu descritos acima. Os nomes de origem e bytes idênticos foram separados quando identificados, mas não se conhece a identidade física de todas as peças ou cenas. A decisão de usar Cist veio do desempenho previamente observado no próprio conjunto: a avaliação é exploratória.

Com esse segundo ajuste, a contagem de uma peça no teste Cist passou de 0/56 para 55/56, e 48/56 tiveram uma caixa única com IoU ≥ 0,5. A leitura de valores foi 0/56 com imagem original e 0/56 com CLAHE antes da supressão. Nos mesmos 49 itens jbhepner, 32 tiveram simultaneamente caixa com IoU ≥ 0,5 e valor correto na imagem original. O mAP@0,50 no teste jbhepner de 51 imagens foi 92,08%; mAP@0,50:0,95, 55,35%.

Os [notebooks 53](53_yolo26_nms_leitura.ipynb) e [54](54_yolo26_nms_samu.ipynb) testam a supressão de caixas sobrepostas por IoU 0,5. Ela foi escolhida após observação de caixas duplicadas e também é exploratória. Nessa amostra de 164 imagens com uma anotação elegível, o detector ajustado com Cist passou de 153/164 para 164/164 imagens com uma detecção; os valores corretos passaram de 56 para 60 com a imagem original e de 66 para 72 com CLAHE. Em Cist, após a supressão, houve uma detecção em 56/56, localização com IoU ≥ 0,5 em 49/56 e valor correto em 0/56 na imagem original ou 1/56 com CLAHE. Uma detecção e um valor correto no Resistor Color Coding não garantem localização correta, pois suas referências de caixa são inconsistentes.

Na contagem Samu, a regra atual de corpo+Cist com supressão e reserva Samu acertou 453/489 imagens positivas e 979/989 imagens sem anotação. Nas **27 imagens com mais de uma peça anotada**, acertou **3/27**, contra 6/27 do YOLO26 Samu isolado. A supressão pode remover peças próximas, e a reserva por imagem não recupera peças omitidas quando a primeira etapa detecta apenas algumas. Os CSVs estão em [resultados/yolo26-nms](resultados/yolo26-nms/).

Em um teste de carregamento pelo caminho do arquivo, o notebook produziu oito detecções na imagem histórica do README, que já contém 14 caixas e textos desenhados sobre a fotografia. Esse arquivo não é uma referência independente nem a imagem original sem marcações; o resultado mostra que essa versão não reproduz a saída histórica e não deve ser interpretado como validação de acerto por resistor.

O [notebook 52](52_yolo26_resolucao.ipynb) comparou o segundo peso sozinho em 640 e 1.280 pixels: no Cist, a contagem exata foi 55/56 e 49/56, respectivamente; nas 27 imagens Samu com múltiplas peças, foi 0/27 e 3/27. O teste usa somente imagens positivas e foi motivado por resultados observados nos mesmos conjuntos; não sustenta uma escolha geral de resolução. O notebook de uso permanece em 640.

## Usar e reproduzir

Os pesos locais ficam em `data/results/camera-local/detector-yolo26-corpo-cist.pt` (padrão atual), `detector-yolo26-corpo.pt`, `detector-yolo26-samu.pt` e `segmentador-complementar.pt`; são ignorados pelo Git. O novo peso tem SHA-256 `baa6dd57ae35edd9f0b1d6f6c6ba2f4b8ccabc6a8a958c90578dec6340aa7518`. O notebook 46 usa a biblioteca isolada Ultralytics 8.4.228 em `data/results/yolo26-local/deps/deps-yolo26-8.4.228`. Defina `RESISTOR_IMAGE` para uma imagem existente; sem a variável, ele executa um exemplo público do ZIP local. A imagem é processada em memória e os valores são candidatos, não medições.

O notebook 46 foi executado no Windows com a RTX 3060 e no Linux da pedrogpu com a RTX 5060. Na pedrogpu os pesos e dependências estão organizados em `/home/pedro/resistor-proposta-notebooks/outputs/yolo26-corpo-v1/runtime` e `/home/pedro/resistor-proposta-notebooks/deps-yolo26-clean`. Defina `RESISTOR_CAMERA_MODEL_DIR` e `RESISTOR_YOLO26_LIB_DIR` para esses diretórios e, para a demonstração sem imagem própria, `RESISTOR_JBHEPNER_ZIP` para o ZIP do dataset. `RESISTOR_PROJECT_ROOT` deve apontar para a cópia do repositório em uso. Para repetir o treinamento, indique um novo `RESISTOR_BODY_OUTPUT` no notebook 43 ou `RESISTOR_BODY_CIST_OUTPUT` no notebook 48; ambos se recusam a substituir um experimento existente.

O próximo avanço necessário é melhorar a detecção de objetos pequenos e imagens com múltiplos resistores, preservar o desempenho entre domínios e avaliar valores em fotos independentes com cada componente anotado. A abordagem atual não satisfaz ainda esses critérios.
