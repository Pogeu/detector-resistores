# Teste com câmera local

Abra e execute `32_camera_local.ipynb` no Jupyter deste computador. Por padrão,
o notebook abre a câmera de índice 2 pelo backend padrão do OpenCV, captura um
quadro em memória e libera o dispositivo. Defina `RESISTOR_CAMERA_INDEX` para
usar outro índice. No Windows, a ordem dos dispositivos pode mudar conforme o
backend; neste ensaio, o backend padrão foi MSMF.

Os quatro pesos e os módulos de inferência estão guardados localmente em
`data/results/camera-local/`. O arquivo `manifest.json` nessa pasta registra as
origens e os hashes dos pesos. Essa pasta é ignorada pelo Git; para reproduzir
em outro computador, copie-a e instale Python, Jupyter, PyTorch, OpenCV,
Ultralytics, NumPy e Albumentations compatíveis com o ambiente original. É
possível apontar `RESISTOR_CAMERA_MODEL_DIR` para uma cópia da pasta. O notebook
usa CUDA quando disponível e CPU caso contrário.

No computador utilizado, o Python 3.11.7 com PyTorch 2.6.0+cu124, Ultralytics
8.3.92, OpenCV 4.11 e GPU RTX 3060 executou o teste. O ambiente do kernel deve
ter as dependências instaladas; a `.venv` do projeto não inclui PyTorch nesta
máquina.

O notebook não salva a imagem nem a incorpora às saídas. As saídas contêm
coordenadas e hipóteses de cores e valores, sem divulgar o quadro. No primeiro
ensaio, os detectores contaram uma peça. O detector geral em 640 sugeriu 10 kΩ
±5%, enquanto as faixas pareciam indicar 1 kΩ ±5% por inspeção visual; não houve
confirmação elétrica. Em outra captura, a configuração em 960 também variou.
Essas diferenças exigem revisão e não constituem avaliação de acurácia.
