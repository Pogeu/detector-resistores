# Trabalho de Processamento de Sinais 2: estado conforme a proposta

Este documento reúne o que pode ser apresentado **com os limites dos dados disponíveis**, sem tratar metas como resultados alcançados. O [notebook principal executado](62_trabalho_proposta.ipynb) concentra a demonstração e os números; a [proposta aprovada](../Proposta_Processamento_de_Sinais_2_Deteccao_de_Resistores_Pedro_Bastos.pdf) permanece a referência do escopo.

## Problema e solução

O trabalho recebe uma **imagem estática de resistores axiais separados**, procura os componentes, conta as caixas e fornece uma leitura candidata de faixas, resistência e tolerância para cada detecção. Vídeos e fitas de alta densidade são extensões, não requisitos da validação principal. A proposta contempla processamento de iluminação e ruído, análise de RGB, HSV e CIELAB, limiarização, morfologia, contornos, detecção aprendida, recorte, alinhamento e leitura das faixas.

O protótipo atual usa YOLO26 para localização, recorte e segmentador complementar para estimar as faixas e decodificar valores. O notebook 62 demonstra o processamento e fornece as posições, a contagem e uma linha por detecção. A regra de reserva e a supressão de duplicatas são exploratórias: podem deixar peças sem detecção ou suprimir caixas próximas. Os notebooks históricos documentam comparações com métodos clássicos, o detector MATLAB e o Automatic Component Analyzer; são referências de experimentos com protocolos próprios, não uma reprodução integral do artigo de Caoile.

**Todas as leituras são apresentadas como candidatas com status “revisar”.** A confiança exibida pelo detector não é uma probabilidade calibrada de que o valor esteja correto. Quando não há sequência decodificada, o valor fica em aberto; a ausência de uma detecção também pode significar que uma peça foi perdida.

## Como demonstrar

Abra o [notebook principal](62_trabalho_proposta.ipynb) no VS Code ou em uma interface Jupyter e execute suas células. Nesta máquina, use o ambiente Python com PyTorch/CUDA, Ultralytics 8.4.228 e as dependências locais já usadas na execução registrada. Sem configuração adicional, o exemplo lê uma imagem pública do dataset que já está baixado. Para analisar uma imagem própria, defina `RESISTOR_IMAGE` com o caminho antes de executar; para visualizar as caixas, defina também `RESISTOR_MOSTRAR_IMAGEM=1`. O código não grava um arquivo de foto, mas uma visualização pode ficar embutida no notebook se suas saídas forem salvas; não publique saídas com imagens privadas.

Na pedrogpu, uma cópia da demonstração e os CSVs necessários estão em `/home/pedro/resistor-proposta-notebooks/outputs/proposta-demonstracao-v1/notebooks`. Use o ambiente `/home/pedro/detector-resistores/.venv` e configure:

```bash
export RESISTOR_PROJECT_ROOT=/home/pedro/resistor-proposta-notebooks/outputs/proposta-demonstracao-v1
export RESISTOR_CAMERA_MODEL_DIR=/home/pedro/resistor-proposta-notebooks/outputs/yolo26-corpo-v1/runtime
export RESISTOR_YOLO26_LIB_DIR=/home/pedro/resistor-proposta-notebooks/deps-yolo26-clean
export RESISTOR_JBHEPNER_ZIP=/home/pedro/resistor-proposta-notebooks/datasets_extras_v20261206/jbhepner_v5/source.zip
```

Os pesos locais e os datasets são externos ao Git. Os caminhos podem ser alterados no ambiente conforme a máquina; o notebook foi executado nesta máquina Windows e na pedrogpu Linux.

## Dados e resultados que podem ser apresentados

O conjunto principal é o **Roboflow Samu**: 9.850 imagens no export, 2.794 imagens com resistor anotado e 3.947 caixas no manifesto utilizado. A divisão por nomes e hashes tem 6.894 imagens de treino, 1.478 de validação e 1.478 de teste. Esse agrupamento reduz algumas duplicações, mas não comprova a separação de peças e cenas. Dados complementares incluem jbhepner/Barrettotte, Cist/Eralp e imagens sintéticas feitas a partir de recortes conhecidos.

| Avaliação | Resultado | Limite |
|---|---:|---|
| Contagem da configuração atual no teste Samu | 1.432/1.478 imagens; 453/489 com resistor anotado | Inclui 989 imagens sem anotação, que podem conter rótulos incompletos. |
| Contagem em imagens Samu com múltiplas peças | 3/27 imagens | São 13 grupos de origem; não valida valores por peça. |
| Localização do **YOLO26 Samu isolado** | mAP@0,50 = 0,926; mAP@0,50:0,95 = 0,752 | Não é a mAP da combinação usada na demonstração; anotações podem incluir terminais. |
| Valor candidato, três conjuntos complementares com uma anotação elegível | 60/164 sem CLAHE | No Resistor Color Coding não se exige IoU; podem existir anotações incompletas ou imagens relacionadas a treinos. |
| jbhepner: caixa IoU ≥ 0,5 e valor correto | 32/49 | Valores são referências dos arquivos, não medições físicas confirmadas. |
| jbhepner: caixa, valor e tolerância corretos | 32/49 | Somente os 49 casos com tolerância de referência; não generaliza para todos os resistores. |
| Cist: valor candidato correto, sem CLAHE | 0/56 | Fotos pequenas e possíveis limitações de rótulo; decisão de incluir Cist foi informada por análises anteriores. |
| Exercício sintético de quatro peças por cena | 20/20 contagens; 57/80 valores com caixa IoU ≥ 0,5 | Recortes conhecidos e reutilizados, 20 colagens artificiais; não comprova desempenho em fotos reais. |

O notebook principal mede ainda tempo de execução em uma amostra pequena, com pesos carregados e imagens já decodificadas. O número é específico do equipamento e das imagens testadas. Os dados e definições das métricas estão nos CSVs e nos [resultados do YOLO26](RESULTADOS_YOLO26_CORPO.md), [diagnóstico de leitura](DIAGNOSTICO_LEITURA.md) e [experimentos com múltiplos](RESULTADOS_MULTIPLOS.md).

## O que ainda falta

A meta de mais de 95% de contagem exata em cenas controladas **não está demonstrada** para as imagens positivas: no Samu, a taxa atual é 453/489, aproximadamente 92,6%; a taxa global inclui muitos rótulos vazios. A leitura da maioria dos recortes legíveis e a confiança da resistência também não estão validadas para imagens independentes com várias peças.

Para concluir a validação da proposta, são necessárias fotografias novas de resistores separados com caixa, sequência de faixas, valor nominal e tolerância conferidos por componente, com treino, validação e teste separados por cena e peça sempre que possível. Enquanto esses dados não estiverem disponíveis, a apresentação deve descrever o protótipo e seus resultados **como experimentais**, sem afirmar que ele identifica corretamente todos os valores ou que atingiu a meta. Os entregáveis finais previstos continuam sendo código em ZIP, relatório em PDF e apresentação em PDF.
