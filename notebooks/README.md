# Trabalho da proposta — notebooks

**Para começar e apresentar o trabalho**, use o [notebook principal executado](62_trabalho_proposta.ipynb)
e o [resumo dos resultados e limitações](TRABALHO_PROPOSTA.md). Os notebooks
abaixo documentam os experimentos anteriores e não precisam ser executados para
acompanhar a demonstração principal.

O objetivo é contar resistores axiais separados em imagens estáticas e estimar
individualmente as faixas, a resistência e a tolerância. Vídeo e fitas densas
ficam fora desta implementação. Leia a [proposta aprovada](../Proposta_Processamento_de_Sinais_2_Deteccao_de_Resistores_Pedro_Bastos.pdf);
o [LaTeX e suas imagens](../docs/proposta/proposta_resistores.tex) também estão no projeto.
Os resultados medidos e suas limitações estão em [RESULTADOS.md](RESULTADOS.md).
Os resumos numéricos estão em [resultados/](resultados/README.md).
As prioridades para melhorar o trabalho, sem ampliar o escopo, estão em
[MELHORIAS.md](MELHORIAS.md).
A [pesquisa complementar](PESQUISA_COMPLEMENTAR.md) e os
[resultados dos novos benchmarks](RESULTADOS_COMPLEMENTARES.md) descrevem as
fontes, condições e limitações das comparações recentes.
O [diagnóstico de leitura e testes com múltiplas peças](RESULTADOS_LEITURA.md)
registra o treino de faixas complementar, candidatos e casos para revisão.
A [pesquisa de implementações no GitHub](PESQUISA_GITHUB.md) compara projetos,
limitações e possibilidades de experimentos dentro da proposta.
Os [testes dessas ideias](RESULTADOS_GITHUB.md) comparam iluminação e leitura
por sequência ou valor direto, com suas limitações de dados e divisão.
A [auditoria e avaliação integrada](RESULTADOS_INTEGRADOS.md) reúne os testes
mais recentes; o [protocolo independente](VALIDACAO_INDEPENDENTE.md) e os
[entregáveis finais previstos](ENTREGAVEIS.md) registram o que ainda falta.
A [validação com os datasets existentes](RESULTADOS_VALIDACAO.md) compara a
configuração congelada com o detector treinado no Samu nas mesmas imagens.

1. `01_dados_e_deteccao.ipynb`: inventário, divisão, pré-processamento,
   treinamento YOLO e avaliação de contagem e localização.
2. `02_faixas_e_integracao.ipynb`: alinhamento, leitura de quatro/cinco faixas,
   avaliação de leitura e saída individual por imagem. As implementações
   anteriores de MATLAB e Automatic Component Analyzer são referências de
   comparação, importadas de `src/`.
3. `03_preprocessamento.ipynb`: comparação exploratória de RGB, HSV e CIELAB
   com redução de ruído e correção de iluminação na validação.
4. `04_segmentacao_faixas.ipynb`: teste do segmentador de faixas HiRes já
   estudado, com avaliação exploratória no conjunto complementar Eralp e
   demonstração com vários resistores.
5. `05_limiar_e_teste.ipynb`: escolha do limiar na validação e avaliação no
   teste reservado. Execute-o depois do notebook 1 e antes da demonstração
   integrada para usar o limiar selecionado.
6. `06_anotacoes_proprias.ipynb`: validação de anotações próprias, separação
   por cena e identidade das peças e avaliação conjunta de contagem, caixas,
   valores e tolerâncias quando as previsões anotadas estiverem disponíveis.
7. `07_treino_faixas.ipynb`: treino e teste de um segmentador de faixas a
   partir de máscaras Barrettotte/HiRes, com grupos separados por valor.
8. `08_benchmark_classico_controlado.ipynb`: comparação controlada de espaços
   de cor, mediana e CLAHE, com seleção na validação do Samu.
9. `09_dados_faixas_complementares.ipynb`: exportação e inventário do dataset
   Jaymarks de faixas, quando uma credencial Roboflow válida estiver disponível.
10. `10_ampliacao_dataset.ipynb`: amplia somente o treino com dados já baixados
    do ResistorDataset de Harish, preservando validação e teste do Samu.
11. `11_haar_cascade.ipynb`: comparação pareada do Haar externo com o detector
    clássico e o YOLO nas mesmas imagens, com intervalos bootstrap.
12. `12_treino_yolo_ampliado.ipynb`: treino e avaliação do YOLO com o conjunto
    ampliado; requer GPU livre e os pesos iniciais genéricos locais.
13. `13_classificadores_de_cor.ipynb`: k-NN e floresta aleatória em pixels de
    faixas previamente identificados por máscaras de referência.
14. `14_teste_integrado_hires.ipynb`: comparação exploratória de dois
    detectores com o mesmo leitor em 106 imagens com um resistor cada.
15. `15_comparacao_leitura_pos_treino.ipynb`: compara os modelos Samu original
    e ampliado com o mesmo leitor nessas 106 imagens e em limiares diferentes.
16. `16_diagnostico_leitura.ipynb`: leitura com entrada, caixa do detector e
    região derivada da máscara de referência; compara iluminação e abstenção.
17. `17_treino_faixas_complementares.ipynb`: adiciona máscaras complementares
    ao treino de segmentação, mantendo validação e teste dos recortes.
18. `18_comparacao_deteccao_leitura.ipynb`: escolhe detector e tratamento na
    validação e avalia o pipeline e a regra empírica de revisão.
19. `19_multiplos_resistores.ipynb`: processa uma imagem por componente e
    avalia fotos reais de múltiplas peças com referências exploratórias.
20. `20_multiplos_sintetico.ipynb`: cria colagens em memória e avalia contagem,
    associação por máscara e leitura por peça.
21. `21_analise_cores.ipynb`: matriz de confusão, métricas por cor e tolerância.
22. `22_benchmark_github.ipynb`: compara correção de iluminação, sequência de
    faixas e valor direto em recortes com rótulos consistentes.
23. `23_auditoria_rotulos.ipynb`: verifica os rótulos com as tabelas da fonte e
    atualiza o manifesto sem inventar sequências.
24. `24_avaliacao_integrada.ipynb`: contagem, caixas e leitura por detecção no
    Samu e em recortes com valor nominal de referência.
25. `25_melhoria_segmentacao.ipynb`: compara variantes de inferência, com
    seleção na validação e análise de cores no teste exploratório.
26. `26_avaliacao_externa_exploratoria.ipynb`: aplica o fluxo a uma amostra
    adicional de Eralp, sem afirmar independência física.
27. `27_validacao_independente.ipynb`: verifica o protocolo e calcula métricas
    quando houver referências próprias e previsões confirmadas.
28. `28_validacao_fotos_proprias.ipynb`: executa a configuração congelada nas
    fotos anotadas e calcula as métricas; fica aguardando enquanto não houver
    arquivo de referências.
29. `29_validacao_datasets.ipynb`: valida a configuração congelada nas bases
    já disponíveis, com as referências apropriadas a cada uma.
30. `30_comparacao_validacao.ipynb`: compara resultados pareados por grupo.
31. `31_calibracao_samu.ipynb`: calibra experimentalmente a confiança do
    detector geral na validação Samu e verifica o efeito nas demais bases.

## Saídas registradas nos notebooks

Os arquivos `.ipynb` incluem as saídas reais das execuções disponíveis; elas são
registros dessas execuções e podem depender de dados, pesos e caminhos locais que
não estão no repositório. Os notebooks 01 e 07 mostram reavaliações de pesos
existentes; o 07 usa o segmentador de 40 épocas. O 04 mostra uma demonstração
com esse segmentador, e o 12 registra o treino executado na GPU local RTX 3060.
Os notebooks 19 a 21 registram os experimentos de múltiplas peças e a análise
de cores; consulte suas ressalvas em [RESULTADOS_LEITURA.md](RESULTADOS_LEITURA.md).

O notebook 06 foi executado sem anotações próprias e informa essa ausência.
O **09 foi executado com erro** porque não havia `ROBOFLOW_API_KEY` configurada;
o download não foi realizado. Uma tentativa anterior com a credencial disponível
retornou HTTP 401. Não há resultados desse dataset a considerar no benchmark.

Mensagens consecutivas de treinamento foram agrupadas para reduzir o tamanho
dos arquivos, preservando seu conteúdo. Caminhos do perfil Windows nas saídas
foram substituídos por `<PERFIL_USUARIO>`.

## Ambiente

Em Windows ou Linux, crie um ambiente Python 3.10 ou superior na raiz e instale
`pip install -e ".[notebooks,notebooks-hires]"`. Instale a variante de PyTorch adequada à sua GPU
conforme a documentação do PyTorch, quando necessário. Inicie o JupyterLab a
partir da raiz (`jupyter lab`) e abra os notebooks; execute as células em ordem.
Os dados originais e os pesos gerados não são incluídos no Git.

Por padrão os dados são lidos de `data/` e os resultados vão para
`outputs/proposta/`. Para um armazenamento remoto ou externo defina, antes de
abrir o Jupyter, `RESISTOR_DATA_ROOT` e `RESISTOR_OUTPUT`. O notebook 2 aceita
`RESISTOR_PROJECT_ROOT` para localizar os manifestos e o código de referência.
Os caminhos esperados dentro da raiz de dados são:

- `sources/roboflow-electronic-components/extracted/{train,valid,test}` para o
  export YOLO do Samu;
- `sources/kaggle-barrettotte/extracted/` para a avaliação complementar de cores.
- `sources/kaggle-eralpozcan/extracted/` e `sources/github-hires/` para o
  teste complementar do segmentador. Suas dependências fazem parte do extra
  `notebooks-hires`.
- `derived/source-detectors/roboflow-resistordataset/` para o complemento do
  notebook 10; `sources/github-jens-segaert/` para o Haar externo do notebook 11.
  O repositório externo não informa uma licença de redistribuição; obtenha-o da
  [fonte original](https://github.com/JensSegaert/Resistorvalue_OpenCV).
  Se o OpenCV do ambiente não incluir `CascadeClassifier`, use uma instalação
  isolada do OpenCV 4 e aponte `RESISTOR_OPENCV_EXTRA` para seu diretório.
- O notebook 09 requer `ROBOFLOW_API_KEY` no ambiente. Nunca registre a chave
  no notebook ou no Git. A credencial anteriormente utilizada retornou 401.
- `RESISTOR_WAIT_GPU=1` faz o notebook 12 aguardar a GPU ficar livre antes do
  treino; sem essa opção, ele falha se a memória disponível for insuficiente.
- Para retomar um treino interrompido, defina `RESISTOR_RESUME_WEIGHTS` com o
  caminho de `weights/last.pt` do próprio treino e execute novamente o notebook
  12 no mesmo ambiente e com os mesmos caminhos de dados.

Na pedrogpu os dados existentes estão em
`/home/pedro/detector-resistores/data`. A execução desta branch foi separada em
`/home/pedro/resistor-proposta-notebooks/outputs`. `RESISTOR_INITIAL_WEIGHTS`
pode apontar para os pesos genéricos locais `yolo11n.pt`. É possível configurar
`RESISTOR_EPOCHS` e `RESISTOR_BATCH`; os padrões são 30 e 8.
Para repetir apenas a avaliação do notebook 1, `RESISTOR_EVALUATE_WEIGHTS`
pode apontar para um checkpoint já treinado na mesma divisão. Não use pesos
treinados com imagens de validação ou teste para afirmar desempenho independente.

Para abrir o Jupyter executando na pedrogpu, crie no computador local o túnel
`ssh -L 8888:127.0.0.1:8888 pedro@192.168.1.57`. Na sessão remota, entre na
cópia desta branch e inicie:

```bash
export RESISTOR_PROJECT_ROOT="$PWD"
export RESISTOR_DATA_ROOT=/home/pedro/detector-resistores/data
export RESISTOR_OUTPUT=/home/pedro/resistor-proposta-notebooks/outputs
/home/pedro/detector-resistores/.venv/bin/jupyter lab --no-browser --ip=127.0.0.1 --port=8888
```

Abra no navegador local o endereço indicado pelo Jupyter, usando o token
apresentado na sessão remota. O processamento e os dados permanecem na pedrogpu.
Para a demonstração integrada do notebook 2 defina `RESISTOR_IMAGE` com o
caminho de uma imagem após concluir o notebook 1. O notebook 4 aceita a mesma
variável e pode receber um peso de detector em `RESISTOR_YOLO_WEIGHTS`.
No notebook 19, `RESISTOR_IMAGE` analisa a fotografia sem gravá-la e apresenta
cores, valores e tolerâncias candidatos por detecção. `RESISTOR_PIPELINE`
aceita `selecionado` ou `pipeline_anterior`; o benchmark de fotos é pulado por
padrão quando há uma imagem informada. Execute 17 e 18 antes de 19 para gerar
os pesos, a configuração e a regra de revisão na pasta `RESISTOR_OUTPUT`.
A regra atual não alcançou o critério mínimo na validação: todos os valores
aparecem com status `revisar`. Candidatos não são confirmações de resistência.
Para experimentar o segmentador treinado no notebook 7, aponte
`RESISTOR_HIRES_WEIGHTS` para `segmentacao-faixas-best.pt` na pasta de saída e
use `RESISTOR_SEG_SIZE=256` (ou o tamanho usado no treinamento).
Na pedrogpu, a versão exploratória de 40 épocas está em
`/home/pedro/resistor-proposta-notebooks/outputs/segmentacao-40ep/segmentacao-faixas-best.pt`.
Para repetir apenas a avaliação do notebook 7, use
`RESISTOR_SEG_EVALUATE_WEIGHTS` com o caminho do checkpoint treinado nessa mesma
divisão, e mantenha `RESISTOR_SEG_SIZE` igual ao usado no treinamento.
Para enviar previsões ao notebook 6, configure também `RESISTOR_IMAGE_ID` com
o mesmo id da anotação e `RESISTOR_OWN_PREDICTIONS` com o caminho JSONL de
saída. O notebook grava somente os metadados da previsão, não a imagem.

Para reproduzir a demonstração preliminar de quatro resistores do pacote
MathWorks na pedrogpu, use no notebook 4 `RESISTOR_YOLO_WEIGHTS` apontando para
`/home/pedro/detector-resistores/data/results/general-yolo-5060/train/weights/best.pt`,
`RESISTOR_IMGSZ=960`, `RESISTOR_CONFIDENCE=0.25`, `RESISTOR_IMAGE` para o arquivo `res13clc.jpg` do pacote
MathWorks e `RESISTOR_REFERENCE` para
`data/manifests/mathworks-res13clc-referencia.json`. Essa referência foi anotada
por inspeção visual e contém apenas uma imagem: não é um teste estatístico.

## YOLO26: ajuste, avaliação e uso

O YOLO26 é a família padrão dos novos experimentos. O [notebook 43](43_yolo26_corpo.ipynb)
ajusta o detector treinado no Samu para localizar corpos; os notebooks
[44](44_yolo26_corpo_leitura.ipynb) e [45](45_yolo26_corpo_contagem.ipynb)
avaliam leitura, localização e contagem. Os notebooks [48](48_yolo26_corpo_cist.ipynb)
a [54](54_yolo26_nms_samu.ipynb) registram o ajuste adicional Cist e os ensaios
de leitura, resolução e supressão de duplicatas.

Para analisar uma imagem sem gravá-la, abra o [notebook 46](46_usar_yolo26.ipynb)
e defina `RESISTOR_IMAGE` com o caminho do arquivo. Os modelos e as dependências
ficam fora do Git; os caminhos no Windows e na pedrogpu estão no
[relatório do ajuste](RESULTADOS_YOLO26_CORPO.md). Essa regra é exploratória e
obteve apenas 3 contagens corretas nas 27 imagens Samu com mais de um resistor;
leitura de valores individuais nessas cenas ainda não foi validada.

Os [notebooks 55 a 61](RESULTADOS_MULTIPLOS.md) comparam resolução, ajuste com
mais exemplos de múltiplas peças, resultados por grupo e um protótipo de
associação de corpos. O protótipo ainda não substitui o notebook 46: melhorou
a contagem em parte do Samu, mas piorou a leitura no teste sintético descrito
no relatório.

## Protocolo e limites

- Para a auditoria dos sete datasets adicionais e a comparação pareada entre
  métodos clássicos e YOLO11, veja [o notebook 38](38_datasets_comparacao.ipynb)
  e [os resultados e suas limitações](RESULTADOS_DATASETS_EXTRAS.md).
- O export Samu possui 9.850 imagens. O manifesto anterior contém 2.794 imagens
  com resistores e 3.947 caixas; não confundir imagens com objetos. O export
  não informa valor ou tolerância.
- O notebook 1 agrupa nomes anteriores ao sufixo Roboflow e cópias idênticas
  antes da divisão aproximada 70/15/15. Isso não prova independência de cena ou
  de componentes físicos: o export não fornece essas identidades. É necessária
  revisão manual para uma avaliação independente dessas condições.
- O Barrettotte complementa a avaliação de valores. Seu manifesto antigo usa
  a imagem inteira como caixa; não há caixa de corpo validada. Não interprete
  essa avaliação como localização correta ou como desempenho final de ponta a
  ponta. Grupos por pasta reduzem, mas não eliminam, possíveis dependências.
- O código mede precisão, recall e mAP de localização, contagem exata, erro de
  contagem, tempo e leitura. As leituras recusadas entram no denominador; a
  confiança do detector não é a confiança do valor. A meta de 95% é uma meta,
  não um resultado já obtido.
- As anotações próprias de caixa, cor, orientação e valor por resistor ainda
  são necessárias para validar a saída integrada em imagens com múltiplas
  peças e objetos separados.
- O checkpoint HiRes é de terceiros; a independência do seu treinamento em
  relação ao Eralp não foi estabelecida, portanto esse teste é exploratório.

## Referências usadas

- Caoile, *Automatic Resistor Value Detection Using Computer Vision and Machine
  Learning*, 2026: [artigo](https://zenodo.org/records/20699559). A proposta
  segue a ideia de localizar a região e classificar as faixas; não reivindica
  reprodução integral dos resultados do artigo.
- [Roboflow Samu](https://universe.roboflow.com/samu-drioq/electronic-components-d6uul),
  [Barrettotte](https://www.kaggle.com/datasets/barrettotte/resistors) e
  [Eralp Ozcan](https://www.kaggle.com/datasets/eralpozcan/resistor-dataset).
- [HiRes](https://github.com/HiRes491/HiRes),
  [detector MATLAB](https://www.mathworks.com/matlabcentral/fileexchange/73099-resistor-color-code-value-detector-from-image)
  e [Automatic Component Analyzer](https://github.com/bytesizedengineering/automatic-component-analyzer).
