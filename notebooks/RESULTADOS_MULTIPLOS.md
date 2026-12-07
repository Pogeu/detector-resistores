# Contagem de múltiplos resistores com YOLO26

O objetivo deste experimento é reduzir os erros de contagem em imagens com mais de um resistor anotado, preservando a linha YOLO26 e o Samu como dataset principal. Nenhum dos testes Samu mede valores ou tolerâncias individuais.

## Resolução e recortes

O [notebook 55](55_yolo26_multiplos.ipynb) comparou o YOLO26 Samu e o YOLO26 de corpo+Cist em resolução integral de 640 ou 1.280 pixels e em recortes 2×2 ou 3×3 com sobreposição de 25%. Todos usam confiança 0,25; detecções de recortes são mescladas com NMS IoU 0,5. Para o detector de corpo, usa-se o modelo Samu como reserva somente quando não há caixa na imagem inteira.

A escolha foi feita na validação: 46 imagens de múltiplas peças anotadas, 60 de uma e 60 sem anotação. O critério foi a média das três proporções de contagem exata; empates usaram menor erro absoluto médio em múltiplas peças. A opção selecionada foi corpo a 1.280 pixels com reserva Samu a 640. Como o conjunto de teste já havia sido examinado para outros experimentos, ele não é um teste prospectivo independente.

| Teste Samu | YOLO26 Samu, 640 | Corpo com reserva, 640 | Escolhido na validação, corpo 1.280 |
|---|---:|---:|---:|
| Contagem exata em 27 imagens com múltiplas peças | 6/27 | 3/27 | 5/27 |
| Contagem exata em 462 imagens com uma peça | 447/462 | 450/462 | 445/462 |
| Contagem exata em 989 imagens sem anotação | 981/989 | 979/989 | 959/989 |

A opção selecionada melhorou a contagem de múltiplas peças em relação à combinação em 640, mas piorou os grupos de peça única e de rótulo vazio. O modelo Samu sozinho contou mais imagens com múltiplas peças corretamente nesta amostra. Rótulos vazios não necessariamente correspondem a negativos verdadeiros.

As 27 imagens com múltiplas peças no teste correspondem a **13 grupos de origem** no manifesto Samu, e as 46 imagens equivalentes da validação correspondem a 18 grupos. Algumas são variantes de uma mesma imagem ou cena; não são 27 cenas independentes. Considerando um grupo correto somente quando todas as suas variantes têm contagem exata, nenhum dos três sistemas da tabela acertou integralmente qualquer um dos 13 grupos. Essa medida é mais estrita e depende da qualidade dos grupos e das anotações.

O [notebook 56](56_yolo26_1280_leitura.ipynb) também aplicou a opção escolhida às mesmas 164 imagens complementares de leitura, usando o mesmo segmentador e sem ajustar parâmetros pelo valor. A versão atual de corpo 640 com NMS acertou 60/164 valores na imagem original e 72/164 com CLAHE; a versão selecionada a 1.280 com reserva acertou 50/164 e 64/164, respectivamente. As imagens têm uma anotação elegível; no Resistor Color Coding a referência de caixa é inconsistente e o valor correto não comprova localização correta. Os conjuntos já participaram de análises anteriores e podem compartilhar peça ou cena com dados de treinamento.

Por esses resultados, a configuração do [notebook de uso](46_usar_yolo26.ipynb) permanece em 640 pixels. Os resultados individuais estão em [resultados/yolo26-multiplos](resultados/yolo26-multiplos/).

## Ajuste com mais exemplos de múltiplos

O [notebook 57](57_ajuste_yolo26_multiplos.ipynb) ajustou o YOLO26 Samu por 20 épocas, a 960 pixels, na RTX 5060. Das 6.894 imagens de treino Samu, 124 têm múltiplas peças anotadas e pertencem a 51 grupos de origem. Todas foram repetidas seis vezes, junto com uma amostra determinística de 620 imagens com uma peça e 620 com rótulo vazio. Apenas a partição de treino foi usada para atualizar pesos. As variantes repetidas não equivalem a novas cenas independentes.

A escolha do checkpoint usou a amostra de validação do notebook 55 e o mesmo critério equilibrado de contagem exata entre múltiplos, um e vazio. O melhor candidato nessa validação foi `best.pt`; o teste já havia sido usado para diagnósticos anteriores, portanto a comparação não é prospectiva.

| Teste Samu | Configuração atual | YOLO26 Samu anterior | Ajuste para múltiplos |
|---|---:|---:|---:|
| Múltiplas peças anotadas | 3/27 | 6/27 | **10/27** |
| Uma peça anotada | 450/462 | 447/462 | **454/462** |
| Sem anotação de peça | 979/989 | **981/989** | 957/989 |

O [notebook 58](58_auditoria_grupos_samu.ipynb) mostra que o ajuste acertou todas as variantes em 3/13 grupos de teste com múltiplas peças; os dois modelos anteriores acertaram 0/13. O ajuste reduziu o erro de contagem em múltiplas peças, mas aumentou as detecções nas imagens sem anotação. Essas imagens podem conter rótulos incompletos, portanto não se pode afirmar que todas as detecções adicionais sejam falsos positivos.

Na leitura de 164 imagens complementares de uma peça, o [notebook 59](59_ajuste_multiplos_leitura.ipynb) não registrou nenhum valor correto com o novo detector isolado, com imagem original nem com CLAHE. A configuração atual marcou 60/164 e 72/164, respectivamente. A comparação não é independente e parte das referências não permite confirmar localização por IoU; ainda assim, o resultado não justifica substituir o leitor atual pelo novo detector sozinho.

## Associação de corpos: protótipo, não padrão

O [notebook 61](61_roteamento_multiplos.ipynb) reuniu previsões já feitas com uma regra proposta após os resultados: quando o novo detector retorna mais de uma caixa, usar sua contagem; nos demais casos, manter a configuração atual. No Samu ela acertou 10/27 imagens com múltiplas peças, 448/462 com uma peça e 975/989 sem anotação. Em relação à configuração atual, melhorou o grupo de múltiplas peças, mas acrescentou erros nos outros grupos. A avaliação é exploratória e não comprova a leitura das peças.

Para examinar a leitura, o [notebook 60](60_multiplos_sinteticos_yolo26.ipynb) montou em memória 20 cenas sintéticas com quatro recortes Barrettotte cada. O protótipo associa caixas previstas de corpo às caixas do detector de múltiplos e recusa a leitura quando não encontra um corpo associado. Exigindo correspondência de caixa por IoU ≥ 0,5, a configuração atual contou corretamente 20/20 cenas e leu corretamente 57/80 valores; o protótipo contou 10/20 e leu 46/80. Ele reconheceu todos os quatro valores em 3 cenas, contra 6 da configuração atual. As origens foram reutilizadas entre cenas e já haviam aparecido em análises, e recortes sintéticos não substituem fotografias reais: não é uma validação independente.

Como o protótipo piorou a leitura nesse teste e ainda não há valores verificados por peça em fotos reais com múltiplos resistores, **não foi adotado como padrão**. O peso experimental está em `data/results/camera-local/detector-yolo26-multiplos.pt` nesta máquina e na pedrogpu, fora do Git; seu SHA-256 é `61fe893f438fb986e39d1116315ff230a1c00be60506131b8ce0ca2110007373`. Os resultados por imagem e por grupo estão em [resultados/yolo26-ajuste-multiplos](resultados/yolo26-ajuste-multiplos/). O notebook 61 usa uma cópia local do manifesto Samu em `data/results/yolo26-local/samu_manifesto.csv`, configurável por `RESISTOR_SAMU_MANIFEST`.
