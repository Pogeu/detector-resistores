# Resultados complementares

Execuções na pedrogpu, em 2 de dezembro de 2026. Os experimentos usam imagens
estáticas e mantêm o Samu como conjunto principal. As partições do Samu e dos
recortes de faixas já foram observadas em trabalhos anteriores: os números
abaixo são exploratórios e não constituem um teste final independente.

## Comparação de localização

Na validação completa do Samu, 1.478 imagens, a melhor das nove combinações
de distância ao fundo foi RGB com filtro de mediana, com F1 de caixas de 18,7%
em IoU ≥ 0,5. No teste completo do Samu essa opção atingiu F1 de 23,2% e
contagem exata em 68,7% das 489 imagens positivas. A contagem exata não exige
que as caixas correspondam às peças corretas; deve ser lida junto do F1.

O detector de Haar Cascade externo foi avaliado em uma amostra estratificada
de 100 imagens positivas e 100 negativas do teste. A tabela abaixo compara as
mesmas imagens, com IoU ≥ 0,5. O limiar de confiança do YOLO é 0,25; o Haar e a
variante de fundo foram escolhidos na validação. O modelo YOLO é o anterior,
treinado apenas no Samu, e não o modelo do treino ampliado.

| Método | Precisão de caixas | Recall | F1 | Contagem exata nas positivas |
| --- | ---: | ---: | ---: | ---: |
| YOLO11n Samu | 76,9% | 91,7% | 83,7% | 93% |
| Distância ao fundo, RGB + mediana | 22,2% | 45,0% | 29,8% | 66% |
| Haar Cascade externo | 0,14% | 0,83% | 0,23% | 14% |

Os intervalos bootstrap estratificados por imagem para o F1 foram 73,0–94,3%
para YOLO, 22,6–39,1% para distância ao fundo e 0–0,74% para Haar. A amostra
foi balanceada deliberadamente; os intervalos não corrigem possíveis fotografias
da mesma peça ou cena e não representam uma população natural. O treino do
cascade externo não foi auditado quanto a sobreposição com o Samu. O teste do
Haar trata somente localização, não reproduz sua leitura de valores. Os
tempos dos métodos clássicos, executados na CPU, não são comparáveis aos do
YOLO calculados anteriormente em GPU.

## Cor com máscaras conhecidas

O notebook 13 usou as mesmas partições de recortes do notebook 07 e amostrou
até 20 pixels por cor e por imagem. Na validação comparou k-NN e floresta
aleatória em RGB e CIELAB; a floresta em RGB teve o melhor F1 macro, 49,9%.
Aplicada a 8.220 pixels amostrados de 112 recortes de teste, atingiu acurácia
de 66,4% e F1 macro de 49,4%. As máscaras de referência dizem onde estão as
faixas: essa medida não inclui localização de faixas, sequência, tolerância
ou acerto do valor, e não deve ser comparada diretamente com a leitura de
valores nem com IoU de segmentação dos notebooks anteriores. Azul, violeta e
prateado não têm pixels de referência nesse teste; previsões erradas dessas
classes ainda entram no F1. O agrupamento por valor não garante peças distintas.

## Teste integrado em imagens individuais

O notebook 14 avaliou as 106 imagens de teste distribuídas pelo HiRes, com
referência de valor e tolerância extraída do nome dos arquivos. As imagens
representam uma peça por foto. Os dois detectores usaram o mesmo segmentador
HiRes, 640 pixels e confiança 0,25; quando havia várias detecções, foi lida a
mais confiante. Os denominadores incluem imagens sem leitura.

| Detector | Detecção em pelo menos uma caixa | Contagem exata de uma peça | Valor correto | Tolerância correta |
| --- | ---: | ---: | ---: | ---: |
| Geral anterior | 66,0% | 41,5% | 44/106 (41,5%) | 45,3% |
| Samu | 71,7% | 39,6% | 15/106 (14,2%) | 17,9% |

A tolerância é avaliada separadamente do valor. Como não há caixas de
referência nesta avaliação, não se pode confirmar a localização por IoU. A
contagem correta não implica que o valor foi lido corretamente. O histórico dos
pesos anteriores e a independência das peças não foram auditados; o resultado
é exploratório e não valida o cenário de múltiplos resistores.

## Ampliação e pendências

O notebook 10 preparou 6.894 imagens Samu de treino e **126 imagens
complementares** de treino do [ResistorDataset de Harish Madhavan](https://universe.roboflow.com/harish-madhavan/resistordataset),
cuja página informa licença CC BY 4.0. A página informa 51 imagens de origem;
as 126 imagens do export derivado não devem ser interpretadas como 126 cenas
independentes. As 1.478 imagens de validação e 1.478 de teste continuam sendo
do Samu. O processo exclui cópias byte a byte; não descarta alterações ou
recortes da mesma cena. Dados e imagens continuam na pedrogpu.

O notebook 12 treinou o YOLO11n por 30 épocas com esse conjunto ampliado,
retomando da época 13 após uma interrupção. Comparando no mesmo teste Samu de
1.478 imagens, com limiares escolhidos separadamente pela validação:

| Medida | Samu original, limiar 0,50 | Treino ampliado, limiar 0,35 |
| --- | ---: | ---: |
| Contagem exata, 489 imagens positivas | 90,8% | 93,5% |
| Contagem exata, todas as imagens | 96,8% | 97,6% |
| Precisão de caixas, IoU ≥ 0,5 | 99,2% | 94,2% |
| Recall de caixas, IoU ≥ 0,5 | 77,6% | 86,3% |
| F1 de caixas | 87,1% | 90,1% |
| Erro absoluto médio de contagem | 0,091 | 0,068 |

O novo modelo melhorou o recall e a contagem exata de imagens positivas, mas
ainda ficou abaixo da meta de 95% para esse recorte. A comparação é
exploratória: esse teste já havia sido consultado, a independência por peça
não foi confirmada e as execuções usaram ambientes diferentes (RTX 5060/Linux
e RTX 3060/Windows). Por isso, o ganho não pode ser atribuído exclusivamente
às imagens adicionais. O detector Samu não possui rótulos de resistência;
essa tabela não mede leitura de valores.

Na comparação integrada posterior do notebook 15, usando o mesmo segmentador
HiRes e confiança 0,25 para ambos os detectores, o modelo ampliado acertou
**8/106 valores**, contra **14/106** do Samu original. Nas mesmas imagens com
confiança 0,25, a contagem exata de uma peça foi 60,4% e 39,6%, respectivamente.
Com os limiares selecionados no Samu (0,35 e 0,50), os acertos de valor foram
8/106 e 5/106. A comparação é exploratória: os nomes dos arquivos fornecem os
valores, mas não há caixas de referência nessa avaliação, e a independência
das peças e pesos não foi estabelecida. Melhor contagem não comprova melhor
leitura. As 106 imagens mostram uma peça por foto e não validam múltiplas peças.

O [dataset de faixas Jaymarks v2](https://universe.roboflow.com/jaymarks-workspace/resistor-and-band-detection-cloe1/dataset/2)
não foi baixado: a API respondeu HTTP 401 à credencial fornecida anteriormente.
O notebook 09 documenta o procedimento de exportação e auditoria sem salvar a
chave. O arquivo de dataset citado por Muminović e Šokić retornou HTTP 404.

Ainda falta um conjunto independente anotado com caixas, faixas, resistência
e tolerância para validar o sistema completo em imagens com várias peças.
