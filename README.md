# Detecção e leitura de resistores

Projeto organizado em notebooks para detectar resistores em imagens, contá-los e estimar seus valores pelas faixas de cor. O desenvolvimento parte dos datasets públicos indicados para o trabalho e mantém o split de teste de cada fonte reservado para avaliação.

## Dados

- **Detecção/contagem:** [Electronic Components, SAMU, versão 2](https://universe.roboflow.com/samu-drioq/electronic-components-d6uul/dataset/2), licença CC BY 4.0. O export tem 8 classes; a preparação mantém somente `Resistor` e conserva imagens sem resistores como negativos.
- **Faixas de cor:** [Resistor and Band Detection, versão 2](https://universe.roboflow.com/jaymarks-workspace/resistor-and-band-detection-cloe1/dataset/2), licença CC BY 4.0. São 1.285 imagens, com caixas para 13 cores de faixa e divisões de treino, validação e teste publicadas.
- **Referência metodológica:** HiRes, que combina detecção, segmentação semântica pixel a pixel e decodificação geométrica. O artigo reporta 85,8% de acerto exato no seu conjunto de 106 imagens; esse número é da publicação, não deste projeto.

Configure `ROBOFLOW_API_KEY` no ambiente do kernel. A chave fica fora do código e do notebook. Execute os notebooks nesta ordem:

1. `00_baixar_datasets.ipynb` — baixa as versões acima em formato YOLO26.
2. `01_preparar_dataset.ipynb` — audita os rótulos e filtra somente a classe `Resistor` do SAMU v2.
3. `02_treinar_detector.ipynb` — treina YOLO26n na RTX 5060 ou em outra GPU compatível.
4. `03_avaliar_detector.ipynb` — mede localização e contagem no split de teste do SAMU v2.
5. `04_treinar_detector_faixas.ipynb` e `05_avaliar_leitura_faixas.ipynb` — treinam as caixas de cores e medem sequência/valor/tolerância no teste de faixas.
6. `06_inferencia_imagens.ipynb` — executa as duas etapas em fotos próprias e registra abstenções.

O dataset baixado fica em `data/raw/`; o conjunto filtrado fica em `data/processed/`. Os arquivos de dados não são necessários para instalar o código: o notebook 00 pode baixá-los novamente. Preserve a atribuição CC BY 4.0 ao reutilizar dados ou imagens.

## Métricas

A detecção e a contagem são avaliadas separadamente da classificação de faixas e do valor final. Como referência, executei os pesos publicados do [HiRes](https://arxiv.org/abs/2606.30179) no teste disponibilizado pelos autores: 90/106 imagens tiveram valor e tolerância exatos com uma única leitura (46/52 de 4 faixas; 44/54 de 5 faixas). O artigo reporta 91/106. Esse resultado pertence à referência publicada e não ao modelo treinado neste projeto.

Os notebooks `07_benchmark_comparativo.ipynb` e `08_analisar_resultados.ipynb` reúnem a comparação de datasets individuais e mesclados, o benchmark externo, a leitura de faixas com YOLO, o baseline clássico e a avaliação ponta a ponta. Nenhuma imagem ilustrativa gerada artificialmente será tratada como resultado experimental.

## Arquivos principais

- `notebooks/` — fluxo de download, preparação, treinamento e avaliação.
- `src/prepare_dataset.py` — filtragem de classe e auditoria das anotações.
- `src/train_detector.py` — treinamento do detector de resistores.
- `src/evaluate_detector.py` — mAP, precisão, recall, erro de contagem e latência.
- `src/band_value.py` — ordenação, código IEC 60062, confiança e abstenção.
- `src/train_band_detector.py` e `src/evaluate_band_detector.py` — treino/avaliação do modelo de faixas.
- `src/resistor_pipeline.py` — detector de resistores + leitura de faixas em imagem completa.
- `data/` e `runs/` — dados e resultados experimentais locais; os notebooks podem regenerá-los.
