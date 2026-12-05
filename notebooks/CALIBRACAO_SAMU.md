# Calibração exploratória do detector geral no Samu

O [notebook 31](31_calibracao_samu.ipynb) investiga os falsos positivos da
configuração congelada do notebook 29. Os pesos e a resolução foram mantidos;
somente o limiar de confiança do detector foi variado. O limiar foi escolhido
no conjunto de **validação** Samu pelo F1 de caixas em IoU ≥ 0,5, incluindo
imagens negativas, com desempate por precisão e contagem total. Entre 17 opções
predefinidas, o escolhido foi **0,90**; a configuração anterior usava 0,25.

Esta investigação começou depois de observar o teste Samu. Portanto, ainda que
o limiar tenha sido escolhido exclusivamente na validação, o resultado de
teste abaixo é **exploratório**, não uma estimativa independente. O histórico
de treinamento do detector geral não está totalmente auditado.

## Samu: caixas e contagem

| Partição e medida | Limiar 0,25 | Limiar 0,90 |
|---|---:|---:|
| Validação: precisão de caixas | 31,2% | 64,7% |
| Validação: recall de caixas | 83,5% | 55,0% |
| Validação: F1 de caixas | 45,4% | 59,5% |
| Teste: precisão de caixas | 35,4% | 74,3% |
| Teste: recall de caixas | 97,8% | 70,4% |
| Teste: F1 de caixas | 52,0% | 72,3% |
| Teste: caixas sem correspondência | 1.079 | 147 |
| Teste: contagem exata em todas as imagens | 47,6% | 85,7% |
| Teste: contagem exata nas positivas | 96,3% | 86,9% |
| Teste: contagem exata nas negativas | 23,6% | 85,1% |

Para conferir a implementação, a varredura foi executada com limiar mínimo
0,01 e as caixas foram filtradas depois; no limiar 0,25, a contagem coincidiu em
**1.478/1.478 imagens** com o resultado previamente salvo no notebook 29.
Os falsos positivos são relativos às anotações e não foram todos inspecionados
manualmente.

## Transferência para as bases de valores

| Base e medida | Limiar 0,25 | Limiar 0,90 |
|---|---:|---:|
| Barrettotte/HiRes: contagem exata | 46/112 | 0/112 |
| Barrettotte/HiRes: contagem, cobertura de máscara e valor candidato corretos | 16/112 | 0/112 |
| Eralp: contagem igual a um | 182/185 | 14/185 |
| Eralp: contagem e valor candidato corretos | 32/185 | 2/185 |

A cobertura de máscara das faixas não equivale a caixa de corpo no Barrettotte;
em Eralp não há caixa manual independente e supõe-se uma peça por imagem. Os
valores são rótulos nominais das fontes, sem confirmação por medição neste
trabalho. O histórico dos pesos e a identidade das peças também não garantem
independência.

O limiar alto reduz caixas não correspondentes ao Samu, mas prejudica muito
as outras bases. **Não foi promovido à configuração padrão.** A regra anterior
de aceitação não é válida automaticamente para um novo limiar; neste
experimento todos os valores continuam como candidatos para revisão.

Os CSVs da validação, a escolha congelada e os resultados por imagem estão em
`resultados/calibracao-geral-samu/`. Dados originais e pesos permanecem na
pedrogpu, fora do Git.
