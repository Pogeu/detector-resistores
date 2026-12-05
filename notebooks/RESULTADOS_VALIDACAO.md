# Validação com os datasets existentes

Sem fotografias próprias confirmadas disponíveis, os notebooks
[29](29_validacao_datasets.ipynb) e [30](30_comparacao_validacao.ipynb)
avaliam a configuração selecionada anteriormente, mantendo os pesos, tamanho
de entrada e limiares fixos. Os resultados por imagem e os intervalos pareados
estão em `resultados/validacao-datasets-congelada/` e
`resultados/comparacao-validacao-pareada/`.

Essas bases já haviam sido examinadas em experimentos anteriores; a origem
completa dos pesos gerais e a identidade física das peças não foram auditadas.
Portanto, estes números são **exploratórios** e não substituem teste com peças
e cenas comprovadamente novas. A ausência de duplicatas byte a byte não prova
independência nem elimina anotações incompletas.

## Contagem e localização no Samu

A comparação usa as mesmas 1.478 imagens de teste, incluindo 489 positivas e
989 sem resistor nas anotações, com associação por IoU ≥ 0,5. O sistema
congelado usa o detector geral antigo, 640 pixels e confiança 0,25; o outro
usa o detector treinado no Samu, 640 pixels e confiança 0,50. Os limiares foram
obtidos em escolhas anteriores, não otimizados neste teste.

| Medida | Detector geral, congelado | Detector treinado no Samu |
|---|---:|---:|
| Contagem exata em todas as imagens | 704/1.478 — 47,6% | 1.431/1.478 — 96,8% |
| Contagem exata nas positivas | 471/489 — 96,3% | 444/489 — 90,8% |
| Contagem exata nas negativas | 233/989 — 23,6% | 987/989 — 99,8% |
| Precisão de caixas | 35,4% | 99,2% |
| Recall de caixas | 97,8% | 77,6% |
| Sem correspondência com a anotação | 1.079 caixas | 4 caixas |

Das 1.079 caixas sem correspondência do detector geral, 1.017 estão em imagens
sem resistor na anotação. É preciso considerar possível incompletude dos
rótulos; não foi feita conferência manual de todas essas caixas. O geral tem
maior recall nas condições testadas, mas seu limiar atual gera muitas caixas
não correspondentes nessa base. Contagem exata não garante caixas bem
localizadas.

O leitor congelado gerou candidatos em 308 das 591 detecções associadas. O
Samu não fornece o valor nominal dessas peças: **não é possível medir ali a
precisão da leitura de resistência**. A política de aceitação previamente
calibrada não aprovou nenhuma leitura; os valores continuam como candidatos
para revisão.

## Leitura de valores disponíveis

| Base e critério | Resultado da configuração congelada |
|---|---:|
| Barrettotte/HiRes: contagem correta, cobertura ≥ 80% da máscara de faixas e valor candidato correto | 16/112 — 14,3% |
| Barrettotte/HiRes: valor correto entre detecções que cobrem a máscara | 19/112 no denominador total |
| Eralp: contagem igual a um e valor candidato correto | 32/185 — 17,3% |

Barrettotte/HiRes usa uma máscara de faixas como associação auxiliar, não uma
caixa de corpo. Eralp não tem caixas independentes no manifesto usado: supõe-se
uma peça por imagem e um valor nominal fornecido pela pasta de origem. Não se
pode confirmar a associação espacial ou a tolerância a partir dessa referência.
Em ambas as bases, os valores corretos acima são **candidatos**, e nenhuma
leitura foi aceita automaticamente pela regra de revisão.

## Comparação pareada

O notebook 30 confirma que as comparações usam os mesmos IDs e calcula
intervalos por reamostragem dos grupos disponíveis: 619 grupos de origem Samu,
14 grupos de valor Barrettotte/HiRes e 37 pastas Eralp. Esses grupos são apenas
aproximações, não identidades físicas comprovadas. Os intervalos não corrigem
possível vazamento, rótulos incompletos, seleção após observar resultados ou
histórico desconhecido dos pesos. Eles não devem ser apresentados como garantia
de desempenho em peças novas.

O experimento de ajuste de limiar, se executado, consta separadamente em
[CALIBRACAO_SAMU.md](CALIBRACAO_SAMU.md); a escolha é feita na validação e o
teste previamente consultado continua exploratório.
