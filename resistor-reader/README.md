# resistor-reader

Contagem, localização e leitura do valor de resistores axiais (código de cores IEC 60062) em imagens.
Projeto final de Processamento de Sinais 2 (UFCIRJ). Autor: Pedro Nicollas Pereira Azevedo Della Torre Bastos.

Dado uma foto com um ou vários resistores, o sistema devolve

* quantos resistores há (detector YOLO26 com inferência em blocos para imagens grandes);
* o valor e a tolerância de cada um (ex.: `4,7 kΩ ±5%`) com uma **confiança calibrada** e um status
  `ok` / `revisar` / `ilegível` (o sistema se abstém quando não tem certeza);
* a imagem anotada, um `.json` e um `.csv` com o resultado.

## Como funciona

```
imagem → pré-processamento → detector YOLO26s (blocos de 1024 px) → caixas
caixa  → recorte → 1ª passada do segmentador (eixo por PCA + listras) → giro para horizontal →
         2ª passada (UNet++/EfficientNet-b2, TTA por espelhamento) → faixas (evidência por coluna) →
         decodificador probabilístico: P(valor, tol | faixas) marginalizando todas as atribuições de
         cores válidas (IEC 60062) × hipóteses (3/4/5 faixas, janela, sentido de leitura, faixas iguais
         coladas) com priors das séries E24/E96/E192, de magnitude e da geometria das faixas.
```

O código fica em `src/resistor_reader/`:

| módulo | função |
|---|---|
| `codes.py` | tabelas IEC 60062, séries E, formatação (`4,7 kΩ`), rótulos HiRes |
| `align.py`, `seg_data.py`, `segment.py` | geometria, dados/augmentations e inferência do segmentador de faixas |
| `bands.py` | eixo do resistor, evidência por coluna, extração de faixas |
| `decode.py` | decodificador probabilístico com priors e calibração por temperatura |
| `detect.py` | detector YOLO com blocos sobrepostos e NMS por IoU + contenção |
| `reader.py`, `pipeline.py` | leitor em duas passadas e pipeline imagem → resultado |
| `classical.py` | linha de base clássica (OpenCV: gray-world, CLAHE, HSV/CIELAB, morfologia) |
| `metrics.py`, `viz.py`, `cli.py` | ECE, risco×cobertura, desenho do resultado, linha de comando |

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]          # torch com CUDA recomendado (testado com torch 2.11 + CUDA 12.8)
# ambiente exato testado: pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
export RESISTOR_READER_WEIGHTS=$PWD/weights    # band_segmenter.pt e resistor_detector.pt
pytest                          # testes unitários (códigos, decodificador, métricas)
```

## Uso

```bash
resistor-reader ler foto.jpg -o resultados/          # imagem, pasta ou várias imagens
resistor-reader ler fotos/ --conf 0.20 --ok-thr 0.80    # valores padrão
resistor-reader video clipe.mp4 -o clipe_anotado.mp4 --json resumo.json   # extensão: rastreia e funde leituras no tempo
resistor-reader cores marrom preto vermelho dourado   # decodifica uma sequência de cores → 1 kΩ ±5%
resistor-reader codificar 4700 --tol 5                # mostra as faixas de um valor
```

```python
from resistor_reader.pipeline import ResistorPipeline
pipe = ResistorPipeline()                      # usa weights/ por padrão
res = pipe.run_file("foto.jpg")
print(res.count)
for r in res.readings:
    print(r.label, r.confidence, r.status, r.alternatives[:2])
```

Sem pesos do detector o pipeline lê a imagem inteira como um único resistor (modo recorte).

Duas opções de robustez, desligadas por padrão na biblioteca (os números do relatório usam o padrão) e ligadas na API do site (`server/web_api.py`):

* `ReaderCfg(rescue=True)`: quando a leitura da 2ª passada fica abaixo de `rescue_below` (0,35, ou seja, ilegível), tenta a leitura de 1 passada e fica com a mais confiante. No RB-2 sobe de 92,4% para 93,6% de acerto exato, sem mudar a precisão dos `ok` (99,1%) e com cobertura de 64,9% para 66,1%; no RB-3, de 92,4% para 92,8%.
* `ResistorPipeline(auto_scale=450, auto_target=200)`: se o lado maior mediano das caixas passar de 450 px (foto macro ou de catálogo, bem fora da escala de treino), a imagem é reduzida para que esse lado fique em 200 px antes da leitura. Imagens dentro da escala de treino não são alteradas.

## Pesos incluídos (`weights/`)

| arquivo | uso |
|---|---|
| `resistor_detector.pt` | detector YOLO26s de uma classe (14 épocas em 14,7 mil imagens) |
| `band_segmenter.pt` | segmentador UNet++/EfficientNet-b2 (13 classes) ajustado às fotos da fita e ao pacote MATLAB; é o modelo padrão |
| `band_segmenter_base.pt` | mesmo segmentador sem a adaptação de domínio (HiRes + fotos da fita); ponto de partida para adaptar a um novo conjunto. Vai só no `.zip` de entrega (não é versionado no git, para manter o repositório pequeno); pode ser regerado com `train_segmenter.py --protocol all` |

## Resultados (resumo; detalhes no relatório)

| teste | resultado |
|---|---|
| RB-2, recortes de grupos inéditos (171) | valor+tolerância exatos **92,4%** (IC95% 87,4–95,5); ECE 0,12; precisão dos `ok` 99,1% com 65% de cobertura |
| RB-3, 40 cenas sintéticas (276 peças) | contagem exata **40/40**; leitura 92,4% (uma passada: 83,3%) |
| RB-1, teste oficial do HiRes (106) | 96,2% (com vazamento de grupos entre treino e teste do HiRes; não é comparável a uma avaliação limpa) |
| RB-4, fotos em fita (4 fotos, 60 resistores) | contagem 15/15/15/14; sem adaptação 4 a 6 de 60; adaptado 53 a 54 de 60 em protocolos que retêm a foto ou a cena |
| RB-5, pacote MATLAB (38 pontuados) | sem adaptação 15/38 (35/38 entre as três melhores); adaptado por imagem 38/38, número otimista |

A linha de base clássica (`classical.py`) fica bem abaixo dos modelos aprendidos e é mantida só como referência.

## Reproduzindo os treinos e benchmarks

Todos os caminhos de dados estão nos próprios scripts (`tools/`):

```bash
python tools/prepare_seg_dataset.py                       # manifest 800 imagens, partições std/group
python tools/train_segmenter.py --manifest M --protocol std|group|all --out runs/seg_x
python tools/prepare_det_dataset.py && python tools/train_detector.py --epochs 14 --fraction 0.75 --imgsz 800   # detector entregue
python tools/eval_reading.py --images DIR --seg seg.pt --det det.pt --out r.csv     # RB-1 (HiRes, valor+tol)
python tools/eval_reading.py --manifest M --protocol group --split test --seg seg_group.pt --out r.csv   # RB-2
python tools/make_composites.py && python tools/eval_scenes.py composites ...       # RB-3 cenas sintéticas
python tools/eval_scenes.py uniform --images 'fotos/*.jpg' --ohms 470 --tol 5 ...   # RB-4 fotos em fita
python tools/oracle_decode.py                             # limite superior do decodificador (máscaras reais)
python tools/make_pseudo_labels.py --labels valores.json ... --conf 0.2 && \
  python tools/train_segmenter.py --extra extra.json --extra-repeat 6 --epochs 12 --lr 1e-4 --init base.pt   # adaptação de domínio
python tools/eval_matlab.py --results saidas/ --labels labels.json                  # RB-5 (pacote MATLAB, rótulos manuais)
python tools/eval_matlab_folds.py --folds folds.json ...                            # RB-5 adaptado, 4 dobras por imagem
python tools/make_figures.py                                                        # gráficos do relatório
```

## Limitações conhecidas

* Resistores axiais com faixas de cor; não lê SMD, potenciômetros nem resistores de fio/cerâmica sem faixas.
* Em resistores de 5 faixas simétricos (marrom … marrom) o sentido de leitura é ambíguo; o decodificador
  devolve as duas hipóteses com probabilidades próximas e marca o resultado como `revisar`.
* As cores marrom/vermelho/laranja variam com a iluminação; o script `make_pseudo_labels.py` permite adaptar
  o segmentador a um novo conjunto de fotos de valor conhecido.
* O detector funde resistores colados lado a lado em uma única caixa (foto 4 da fita: 14 de 15) e detecta LEDs e
  capacitores como resistores no pacote MATLAB (3 falsos positivos).
* O segmentador mantém um deslocamento de domínio: em fotos de um tipo novo, sem adaptação, a confiança `ok` é alta
  demais. Adapte com `make_pseudo_labels.py` antes de confiar nos status.
* O modo vídeo foi validado apenas em testes unitários e em vídeo sintético.
* Treinos e avaliações pesados disputam GPU e RAM com outros serviços da máquina; evite rodar vários em paralelo
  (um estouro de memória durante o desenvolvimento chegou a derrubar outro serviço).
* Rótulos do conjunto de segmentação contêm ruído (ex.: `4B-23R`, valor que não existe em série E24).
