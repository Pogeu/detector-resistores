# Pesquisa complementar: resistores em imagens

O escopo permanece o da proposta: fotografias estáticas de resistores axiais
separados, com contagem e leitura das faixas. O Samu continua como conjunto
principal. Os números dos artigos abaixo foram medidos em bases e protocolos
próprios; não são diretamente comparáveis com o nosso teste.

| Fonte | Abordagem e contribuição para o projeto | Limite |
| --- | --- | --- |
| [HiRes — AlHamidi et al. (2026)](https://arxiv.org/abs/2606.30179) | YOLOv8n, segmentação UNet++/EfficientNet-B2, projeção no eixo e decodificação geométrica; inspira a avaliação separada das etapas. | Preprint submetido; pesos e dados dos autores podem compartilhar origem com conjuntos usados aqui. Os 85,8% informados no artigo não são resultado nosso. |
| [Şerban e Hobincu (2021)](https://www.romjist.ro/full-texts/paper696.pdf) | Pré-processamento, segmentação, rotação, leitura da sequência e tolerância; reforça a comparação entre métodos clássicos. | A validação publicada usa protocolo próprio. |
| [Muminović e Šokić (2019)](https://people.etf.unsa.ba/~esokic/mypapers/2019ICAT_2.pdf) | Segmentação, alinhamento e classificação baseada em atributos de cor; alternativas como SVM podem ser comparadas em faixas anotadas. | O endereço do dataset indicado no artigo retornou HTTP 404 na tentativa de acesso. |
| [Shikama e Sugihara (2016)](https://doi.org/10.1541/ieejeiss.136.1532) | Propõe escolher regiões menos afetadas por reflexos especulares para reconhecer cores; sugere amostragem por faixas paralelas e teste de iluminação. | A taxa de 99% é dos autores, em seu experimento, não deste projeto. |
| [Jung (2019)](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART002483262) | Segmentação das faixas em HSI; motivação para testar representações de cor com mesmo protocolo. | Não equivale a uma reprodução integral do método. |
| [Demir et al. (2018)](https://doi.org/10.1109/IS.2018.8710533) | Filtragem não linear, HSV e agrupamento por distância para cores. | O trabalho original usa vídeo; apenas as operações em quadros isolados interessam ao escopo atual. |
| [Resistorvalue_OpenCV — Jens Segaert](https://github.com/JensSegaert/Resistorvalue_OpenCV) | Haar Cascade para localizar, limiar adaptativo, HSV e k-NN para classificar cores. O notebook 11 testa o cascade; o 13 testa classificadores próprios com máscaras conhecidas. | Não é uma reprodução integral do projeto; a licença de redistribuição não foi identificada. |

## Dataset complementar candidato

- [Jaymarks, Resistor and Band Detection v2](https://universe.roboflow.com/jaymarks-workspace/resistor-and-band-detection-cloe1/dataset/2): 1.285 imagens, anotações de caixas de cores das faixas, licença informada CC BY 4.0. A versão informa 974/180/131 imagens nas partições originais e usa redimensionamento para 640 × 640. É complementar para analisar as cores, não substitui a anotação de corpo no Samu nem prova leitura de valores. O notebook `09` baixa e audita o export; deve-se conferir sua licença e anotações antes de redistribuí-lo ou treiná-lo.
- [Muminović e Šokić — dataset original](https://people.etf.unsa.ba/~esokic/ResistorDataset/ResistorDataset.zip): endereço citado no artigo indisponível (404) na verificação de 2 de dezembro de 2026; não foi incorporado.
- [Harish Madhavan — ResistorDataset](https://universe.roboflow.com/harish-madhavan/resistordataset): fonte CC BY 4.0 já disponível no servidor. O export convertido acrescentou 126 imagens ao treino Samu; a página lista 51 imagens de origem, portanto não são 126 cenas independentes.

## Interpretação e avaliação

O notebook `08` usa o mesmo algoritmo de distância ao fundo, Otsu, morfologia e critérios geométricos em RGB, HSV e CIELAB, com original, mediana e CLAHE. A opção é escolhida na validação pelo F1 de caixas a IoU 0,5 e a contagem de positivas é informada à parte. A partição de teste já foi observada em experimentos anteriores e, por isso, este resultado é exploratório. Os espaços têm escalas próprias; a distância e os filtros são escolhas experimentais, não reproduções integrais dos artigos.

Para uma comparação de leitura, é necessário avaliar cada método nas mesmas caixas e valores de referência e incluir recusas. Duplicatas exatas não identificam versões redimensionadas nem fotografias da mesma peça; retenha um conjunto independente por cena e componente antes de fazer afirmações de generalização.
