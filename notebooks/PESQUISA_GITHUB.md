# Pesquisa de implementações no GitHub

Pesquisa realizada em 3 de dezembro de 2026 para o trabalho de contagem e leitura
de resistores axiais separados em imagens. Foram consultados README, arquivos de
código e, quando disponíveis, notebooks e descrições de dados. Esta é uma análise
das implementações; os testes posteriores estão em [RESULTADOS_GITHUB.md](RESULTADOS_GITHUB.md).
O Samu continua sendo o conjunto principal de detecção da proposta; bases de
faixas e valores são complementares.

## Projetos já considerados no nosso trabalho

| Repositório | Abordagem | Situação no projeto |
|---|---|---|
| [HiRes](https://github.com/HiRes491/HiRes) | Detecção YOLO, segmentação de faixas, geometria e decodificação em cascata. | Pesos e leitor de terceiros já avaliados em experimentos exploratórios. A independência dos pesos em relação a todos os dados de avaliação não está demonstrada. |
| [Resistorvalue_OpenCV](https://github.com/JensSegaert/Resistorvalue_OpenCV) | Haar para localização; filtro bilateral, limiar adaptativo, HSV e classificação de cor. O projeto também descreve calibração com agrupamento de cores. | O Haar foi comparado no notebook 11; classificadores próprios são avaliados no 13. Isso não significa que todo o pipeline original foi reproduzido. |
| [ResistorPrediction](https://github.com/nichyjt/ResistorPrediction) | Pré-processamento e classificador SVM de cores para resistores de quatro faixas. | Nosso adaptador reproduziu 90/90 previsões do CSV original; 54/90 foram consideradas aceitáveis pelo critério do autor. O resultado inclui previsões sem tolerância correta e não é uma avaliação independente nossa. |
| [Automatic Component Analyzer](https://github.com/bytesizedengineering/automatic-component-analyzer) | OpenCV e análise das faixas em condições de aquisição controladas. | Código analisado e adaptador sem interface avaliado com imagens MATLAB. O repositório informa licença GPL-3.0; conferir condições antes de incorporar código. |
| [ResistorScanner](https://github.com/thegouger/ResistorScanner) | Limiares de cor e contornos em região pequena; ordenação pela posição. Assume tolerância à direita e recomenda fundo claro. | Já listado em `NOTES.md`; isso, por si só, não comprova execução integral. O controle de aquisição é uma referência, mas câmera/vídeo não são objetivo principal desta proposta. |

Detalhes dos experimentos já realizados: [RESULTADOS.md](RESULTADOS.md),
[RESULTADOS_LEITURA.md](RESULTADOS_LEITURA.md) e
[SOURCES_AND_APPROACHES.md](../benchmarks/SOURCES_AND_APPROACHES.md).

## Repositórios adicionais analisados

### 1. Classificador por valor completo — Specialist Model

[Hsalbina6/automated-resistor-value-recognition](https://github.com/Hsalbina6/automated-resistor-value-recognition)
treina YOLO para classificar o resistor inteiro entre valores conhecidos. Seu
[notebook](https://github.com/Hsalbina6/automated-resistor-value-recognition/blob/main/CODE/Specialist_Model%20(2).ipynb)
usa YOLO11s, divisão configurada em 90% para treino e avaliação na validação.
O README informa dados limitados e descreve uma alternativa por faixas como mais
sensível a iluminação e ordem. Dados e pesos são referenciados por links externos;
sua disponibilidade e licença de uso não foram verificadas nesta pesquisa.

**Interesse:** comparar um classificador de valor completo com nosso leitor por
faixas como método complementar. É limitado às classes treinadas: peças de valor
desconhecido ou fora de distribuição podem ser classificadas incorretamente.
Não usar a classe prevista como confirmação independente automática.

### 2. Rede de faixas e sequência completa — ohmnist

[kazar4/ohmnist](https://github.com/kazar4/ohmnist) contém uma CNN para um
recorte de faixa e outra que prevê cinco posições de cor a partir do resistor
inteiro. Em [create_images.py](https://github.com/kazar4/ohmnist/blob/main/create_images.py),
as faixas são extraídas da mesma imagem antes de uma divisão aleatória por
recorte. Isso permite que faixas da mesma imagem apareçam em treino e teste,
portanto não demonstra generalização para novas peças ou cenas. O código também
contém caminhos locais e dependências que precisariam ser ajustados.

**Interesse:** testar uma rede de múltiplas saídas para a sequência ordenada,
com divisão por peça/cena anterior à extração de recortes; comparar com nosso
segmentador e classificador por faixa. A proposta é experimental: número e
orientação de faixas precisam de tratamento explícito.

### 3. Correção de iluminação e reflexos — Resistor Color Code Recognizer

[kpongthana-ctrl/Resistor-Color-Code-Recognizer](https://github.com/kpongthana-ctrl/Resistor-Color-Code-Recognizer)
usa OpenCV para quatro faixas. O [código](https://github.com/kpongthana-ctrl/Resistor-Color-Code-Recognizer/blob/main/main.py)
inclui recorte orientado por `minAreaRect`, tentativa de definir o sentido pela
faixa metálica, preenchimento de regiões brilhantes, normalização de iluminação,
morfologia, mediana HSV e cálculo da resistência. Os intervalos de ouro e amarelo
se sobrepõem no código; a regra que retorna ouro é verificada antes de amarelo,
de modo que a classificação de amarelo pode ser prejudicada em certas faixas
de saturação e brilho. Não há avaliação independente demonstrada no README.

**Interesse:** testar normalização de sombras e tratamento de reflexos em
ablação, com e sem cada etapa. O preenchimento pode alterar cores reais, e a
orientação pela faixa metálica não cobre toda tolerância possível.

### 4. Faixas por HSV, limiar adaptativo e contornos — CVResist

[SupreethRao99/CVResist](https://github.com/SupreethRao99/CVResist) aplica
filtro bilateral, limiar adaptativo, máscaras HSV e filtros de contorno; ordena
as faixas pela coordenada horizontal. O
[código](https://github.com/SupreethRao99/CVResist/blob/master/CVresist.py)
pressupõe orientação conhecida e seu cálculo não implementa o tratamento
completo da tolerância metálica. O próprio autor aponta a dependência de luz e
balanço de branco. É uma linha de base clássica, semelhante a partes do método
de Jens; não demonstra superioridade ao nosso sistema.

### 5. Um exemplo de limitação na ordem das cores

[Aarthi3730/RecognitionofResistorValueUsingOpenCV](https://github.com/Aarthi3730/RecognitionofResistorValueUsingOpenCV)
seleciona o maior contorno e procura cores HSV. No
[código](https://github.com/Aarthi3730/RecognitionofResistorValueUsingOpenCV/blob/main/main.py),
as cores são acumuladas na ordem do dicionário, não na ordem espacial das
faixas. Por isso sua leitura não serve como referência confiável sem correção;
a hipótese do maior contorno também não resolve várias peças. É útil como
exemplo do que verificar, não como candidato prioritário ao benchmark.

### 6. Classificação direta de componente — não lê valor

[JamieMals/OpenCV-resistor-detector](https://github.com/JamieMals/OpenCV-resistor-detector)
usa uma CNN para classificar imagens como contendo ou não um resistor. Não
fornece contagem de vários objetos nem leitura de resistência. Projetos de
componentes com YOLO, como [este](https://github.com/hassanmroueh2003/Electronic-Component-Detection-using-YOLOv8),
podem localizar resistores, mas identificar a classe *resistor* não determina
seu valor. Servem como candidatos a detector, não como solução completa.

### 7. YOLO seguido de modelo visual remoto

[circuit_detector_app](https://github.com/supunabeywickrama/circuit_detector_app)
descreve YOLOv8 para detectar componentes e envia recortes de resistores a um
modelo visual remoto para interpretar as faixas. É uma arquitetura diferente,
mas não há na documentação consultada um teste pareado e independente que
comprove melhor leitura que a nossa. Depende de serviço externo e envio dos
recortes; não é prioridade para o escopo da proposta.

## Próximas comparações recomendadas

1. **Iluminação e reflexos:** testar, isoladamente, normalização de sombras e
   tratamento de reflexo, comparando com original e CLAHE. Escolher parâmetros
   apenas na validação e avaliar cor por faixa, valor e tolerância no teste.
2. **Sequência de faixas:** comparar nosso segmentador mais decodificador com
   uma rede de múltiplas saídas inspirada no ohmnist. Separar por peça e cena
   antes de produzir recortes, evitando vazamento entre conjuntos.
3. **Valor completo:** treinar um classificador das classes com rótulo
   disponível e verificar erros em valores não vistos. Comparar como abordagem
   complementar, preservando a leitura por código de cores e a opção de revisão.
4. **Avaliação conjunta:** usar as mesmas imagens e referências para contagem,
   localização, leitura por peça, cobertura, tolerância e tempo; documentar
   condições de iluminação e divisão dos dados. Fotos sem valor confirmado
   continuam exploratórias, não servem como gabarito independente.

Os códigos acima foram examinados, mas não copiados ou executados nesta etapa.
Na consulta à API do GitHub, HiRes, Jens, ResistorPrediction, CVResist, ohmnist,
Specialist e Recognizer não apresentaram licença identificada; verificar cada
arquivo e suas dependências antes de redistribuir ou incorporar código/pesos.
