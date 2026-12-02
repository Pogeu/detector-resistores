# Diagnóstico e melhorias de leitura

Experimentos executados na RTX 5060 da pedrogpu. O Samu permanece o conjunto
principal para detecção; as máscaras Barrettotte/HiRes são complementares para
as faixas. Todos os resultados abaixo são **exploratórios**: imagens do teste
já foram consultadas em trabalhos anteriores, o histórico de alguns pesos não
foi auditado e não há garantia de separação por peça física.

## Onde a leitura falha

O notebook 16 comparou o mesmo leitor em 112 recortes de teste:

- Com a imagem já recortada e o segmentador anterior de 40 épocas, acertou
  **67/112 valores**.
- Com a caixa obtida pelo detector Samu ampliado, confiança 0,35, houve ao menos
  uma detecção em **3/112 imagens** e apenas **1/112 valor correto**. São
  recortes de outra distribuição, não o teste principal de localização Samu.
- Ao decodificar diretamente as **máscaras de referência**, sem prever suas
  cores nem posições, acertou **107/112 valores**. É um oráculo de diagnóstico,
  indisponível na aplicação: sugere que localizar e segmentar as faixas limita
  bastante o resultado. A região derivada da máscara não é uma caixa anotada do
  corpo e tampouco está disponível na inferência.

CLAHE e normalização pelo cinza médio foram comparados com a imagem original;
o melhor tratamento variou com o recorte. O experimento não prova que uma
correção seja universalmente superior. O leitor HiRes de terceiros também foi
medido, mas pode ter usado imagens relacionadas durante seu treinamento.

## Treino com máscaras complementares

O notebook 17 acrescentou **107 recortes com máscaras** ao treino de 487
recortes Barrettotte. As partições mantiveram 94 recortes de validação e 112
de teste. Nenhum arquivo complementar foi encontrado duplicado byte a byte;
essa verificação não encontra recortes e versões diferentes da mesma cena.
Os dois modelos usaram UNet++/EfficientNet-B2, 256 pixels e 40 épocas. A
escolha do modelo usou IoU na validação.

| Métrica no teste de recortes | Anterior | Complementar |
| --- | ---: | ---: |
| Valor nominal correto, incluindo recusas | 67/112 (59,8%) | 74/112 (66,1%) |
| Leituras emitidas | 108/112 | 111/112 |
| IoU média das faixas | 0,561 | 0,558 |
| Tolerância correta | 95/112 (84,8%) | 97/112 (86,6%) |
| Valor dentro da tolerância de referência | 71/112 (63,4%) | 88/112 (78,6%) |

O treino complementar aumentou os valores exatos nesse teste, mas a IoU média
ficou praticamente igual. A comparação não comprova generalização; a escolha
anterior de ampliar o treino ocorreu depois de consultar esse mesmo teste.

Na análise por cor do notebook 21, o novo modelo teve recall de **4,4% para
branco** (1.081 de 24.569 pixels reais). Para cinza, o recall subiu de 11,1%
para 94,7%, mas a precisão caiu de 85,1% para 45,6%: mais cinza foi recuperado
à custa de mais falsos positivos. Não há pixels reais de azul, violeta ou
prateado nesse teste; seu recall é indefinido, embora falsas previsões sejam
contadas. As matrizes e os suportes estão nos CSVs de `resultados/leitura/`.

## Detector e regra de revisão

O notebook 18 comparou três detectores, duas resoluções e dois tratamentos
das cores nas mesmas imagens. Na validação escolheu o detector geral anterior
em 640 pixels, segmentador complementar e CLAHE. No teste exploratório foram
**27 valores corretos em 112 imagens**; o sistema emitiu 37 candidatos, dos
quais 10 não correspondiam ao valor de referência. A origem dos pesos gerais
pode se sobrepor aos dados; a cobertura das faixas mede interseção com máscaras,
não IoU com caixas de corpo.

Uma regra empírica para aceitar leituras foi procurada apenas na validação.
Exigiu pelo menos 10 leituras e limite inferior do intervalo Wilson de 95%
igual ou superior a 90% para a precisão.
Nenhuma opção alcançou esse critério; assim a regra atualmente marca **todas
as leituras para revisão**. O notebook mantém visíveis valores e faixas
*candidatos*, sem apresentá-los como confirmação. O limite estatístico não
resolve dependência entre cenas, múltiplas escolhas nem substitui calibração em
um conjunto independente. A média de confiança da segmentação não é uma
probabilidade calibrada de que a resistência esteja correta. A configuração
registra os hashes dos pesos e do manifesto de validação; os notebooks de
inferência recusam a configuração se os pesos não corresponderem. Essa recusa
foi exercitada alterando isoladamente cada hash, sem gerar previsões.

## Vários resistores

O notebook 19 avalia seis fotos MathWorks com 15 peças no total. Contagens e
valores foram inferidos visualmente, sem medição. As caixas foram sugeridas pelo
detector geral e inspecionadas visualmente, o que pode favorecer sua associação
por IoU. As fotos são da mesma série e podem repetir peças; não são teste
independente. Tolerâncias de 11 das 15 peças não foram confirmadas.

| Pipeline | Fotos com contagem exata | Peças associadas | Valores candidatos corretos |
| --- | ---: | ---: | ---: |
| Geral + HiRes anterior + alternativa MATLAB | 6/6 | 15/15 | 13/15 |
| Configuração escolhida na validação | 6/6 | 15/15 | 4/15 |
| Samu ampliado + segmentador complementar | 0/6 | 0/15 | 0/15 |

Na primeira linha, os outros dois resistores ficaram sem valor candidato. As
15 leituras permanecem com status **revisar**, inclusive as 13 candidatas
corretas; em quatro peças com tolerância estimada, duas tolerâncias candidatas
coincidiram. O melhor resultado observado nessa série não é uma escolha validada
para outras cenas.

O notebook 20 também montou **28 colagens em memória**, com 112 resistores de
recortes de teste já conhecidos. A configuração selecionada acertou a contagem
em 19/28 colagens, associou 102/112 peças por cobertura de máscara e gerou
63/112 candidatos corretos. O pipeline anterior teve 11/28 contagens exatas,
92/112 associações e 84/112 candidatos corretos, além de 16 detecções sem
associação. Essas colagens são artificiais; cobertura de máscara não é IoU de
corpo. Como nenhuma regra de aceitação passou na validação, não há valores
confirmados exibidos nesses testes.

## Uso e pendência

O notebook `19_multiplos_resistores.ipynb` aceita `RESISTOR_IMAGE` e apresenta
uma linha por detecção com posição, cores e valor candidatos, tolerância e
status; não grava a fotografia. `RESISTOR_PIPELINE` permite `selecionado` ou
`pipeline_anterior`. Quando uma imagem é informada, o benchmark é pulado por
padrão. Os dados, pesos e artefatos pesados permanecem na pedrogpu; o novo
segmentador está em `outputs/segmentacao-complementar/segmentacao-faixas-best.pt`.

Falta validar com fotografias novas de resistores separados, caixas desenhadas
independentemente, valores/tolerâncias confirmados e divisão por cena e peça.
Essa validação é necessária antes de afirmar desempenho de identificação em
imagens reais com múltiplas peças.
