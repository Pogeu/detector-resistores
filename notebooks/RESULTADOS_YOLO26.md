# Comparação YOLO26n e YOLO11n

O YOLO26n foi treinado na RTX 5060 da pedrogpu com o conjunto principal Samu já preparado para o YOLO11n: 6.894 imagens de treino, 1.478 de validação e 1.478 de teste. Ambos partiram de pesos oficiais pré-treinados e usaram 30 épocas, imagens de 640 pixels, lote 8, semente 42 e os mesmos parâmetros explícitos de aumento de dados. A escolha do melhor checkpoint usou somente a validação. O YOLO11 foi treinado com Ultralytics 8.3.92 e o YOLO26 com 8.4.228; diferenças de arquitetura, implementação e receita automática impedem atribuir o resultado exclusivamente à arquitetura.

Os notebooks executados são [39 — treino e teste Samu](39_yolo26_samu.ipynb) e [40 — leitura nos datasets adicionais](40_yolo26_datasets_extras.ipynb). Ambos os detectores foram avaliados com Ultralytics 8.4.228; os arquivos de métricas e resultados por imagem estão em [resultados/yolo26-samu](resultados/yolo26-samu/).

## Detecção e contagem no teste Samu

O teste contém 1.478 imagens, das quais 489 têm pelo menos um resistor anotado, e 604 resistores anotados ao todo. Há 989 imagens sem anotação de resistor. As métricas de contagem usam confiança 0,25; a correspondência entre caixas usa IoU ≥ 0,50. O mAP usa a rotina de avaliação da biblioteca, ao longo dos limiares de confiança.

| Métrica | YOLO11n | YOLO26n |
|---|---:|---:|
| mAP@0,50 | 87,92% | 92,60% |
| mAP@0,50:0,95 | 78,10% | 75,22% |
| Recall das caixas, IoU ≥ 0,50 e confiança 0,25 | 83,94% | 87,91% |
| Precisão das caixas, IoU ≥ 0,50 e confiança 0,25 | 76,70% | 81,19% |
| Contagem exata: todas as imagens | 1.417/1.478 (95,87%) | 1.434/1.478 (97,02%) |
| Contagem exata: imagens com resistores anotados | 442/489 (90,39%) | 453/489 (92,64%) |
| Erro absoluto médio de contagem por imagem | 0,125 | 0,081 |

O YOLO26n se saiu melhor em contagem e em mAP@0,50; o YOLO11n obteve mAP@0,50:0,95 maior, que inclui critérios mais estritos de sobreposição. A contagem exata nas imagens positivas deve ser apresentada junto ao resultado geral, pois a maioria das imagens não tem resistores anotados. A preparação agrupou arquivos por nome e hash, mas não comprova que todas as peças ou cenas sejam independentes entre treino e teste.

No ensaio de inferência em lotes de oito, incluindo leitura das imagens, o tempo médio por imagem foi de aproximadamente 2,85 ms para o YOLO11n e 2,80 ms para o YOLO26n na RTX 5060. Trata-se de uma medição de rendimento em uma execução, não de latência de uma única foto, e pode variar conforme carga, sistema e hardware.

## Leitura de valores nos datasets adicionais

Em ambos os casos o detector fornece o recorte a **um mesmo segmentador complementar de faixas**. Não se trata de leitura feita pelo YOLO isoladamente. Avaliamos as mesmas 164 imagens elegíveis usadas no notebook 38, com confiança 0,25 para ambos os detectores; o notebook 38 usou 0,50 para o YOLO11 Samu, portanto seus números não são diretamente comparáveis. As 164 imagens têm uma anotação elegível cada: 59 de Resistor Color Coding, 49 de jbhepner/Barrettotte e 56 de Cist/Eralp. Foram excluídos 17 rótulos vazios do Cist, inclusive casos com resistores visíveis.

| Resultado sobre as 164 imagens | YOLO11n + segmentador | YOLO26n + segmentador |
|---|---:|---:|
| Uma detecção na imagem | 49/164 | 46/164 |
| Valor correto, imagem original | 2/164 | 0/164 |
| Valor correto, com CLAHE | 3/164 | 2/164 |

A contagem de uma detecção, por si só, não garante que a caixa esteja no resistor. Nas 105 imagens dos conjuntos jbhepner e Cist com caixa de referência, nenhum dos dois sistemas obteve simultaneamente uma detecção com IoU ≥ 0,50 e valor correto. A referência por classe do Resistor Color Coding foi usada para valor, sem pontuar localização naquele conjunto. As anotações e a possível repetição de peças ou cenas entre divisões têm limitações descritas no [notebook 38](38_datasets_comparacao.ipynb) e em [RESULTADOS_DATASETS_EXTRAS.md](RESULTADOS_DATASETS_EXTRAS.md). Os resultados externos são exploratórios e não validam a leitura de resistências em condições gerais.

O checkpoint final do YOLO26n tem SHA-256 `2ca481e1e632d1816f139c3a5f6b252c3d3f66c8268eec98c4dee069cc147b4a`; foi mantido na pedrogpu e em `data/results/camera-local/detector-yolo26-samu.pt` nesta máquina. Pesos e datasets ficam fora do Git. Para reproduzir, configure os caminhos e versões indicados nos notebooks; a leitura complementar usa ainda as dependências e o segmentador documentados no notebook 38.
