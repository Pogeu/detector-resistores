# Auditoria e comparação em datasets adicionais

Os sete exports e seus arquivos originais estão em
`data/sources/datasets_extras_v20261206/` nesta máquina. Foram baixados também
na pedrogpu. Os ZIPs locais foram conferidos por SHA-256 contra as cópias na
pedrogpu; os hashes estão em [arquivos_sha256.csv](resultados/datasets-extras/arquivos_sha256.csv).
Os dados originais são externos ao Git. Os conjuntos declaram licença CC BY 4.0
em seus arquivos de atribuição; conferir a origem das imagens antes de redistribuir.

O [notebook 38 executado](38_datasets_comparacao.ipynb) contém a auditoria,
as inferências e as métricas. O [CSV por imagem](resultados/datasets-extras/comparacao_por_imagem.csv)
permite conferir cada resultado. O dataset principal da proposta continua sendo
o Samu; estes conjuntos são complementares.

## Anotações disponíveis

| Export | Imagens de teste | O que foi encontrado |
| --- | ---: | --- |
| ResistorV1 v7 | 127 | O export tem 12 classes de **faixas**, sem classes de corpo ou valores; a lista geral do projeto incluía mais classes. |
| jbhepner v5 | 52 | Corpo e cores de faixas; 49 nomes de teste correspondem ao manifesto Barrettotte usado no projeto. |
| Resistor Color Coding v3 | 80 | Cinco classes de valor e polígonos; 59 imagens têm uma anotação e 21 têm várias. Foram observadas anotações duplicadas sobre uma mesma peça. |
| Resistor Value Determination v6 | 28 | Máscaras semânticas; verificados tamanho, legibilidade e índices de classe em 655 máscaras das três partições. Máscaras semânticas não identificam automaticamente instâncias separadas. |
| Jaymarks v2 | 131 | Classes de cores de faixas, sem classe de corpo; 128 nomes correspondem ao Barrettotte. |
| ResistorAI v5 | 180 | Uma classe genérica de faixas, sem cor nem valor. |
| Cist v1 | 73 | Seis classes de valor; 56 imagens têm uma anotação. As outras 17 têm rótulo vazio, apesar de haver resistores visíveis em algumas: foram excluídas, não tratadas como negativas. |

Foram verificados presença dos rótulos e formato/intervalo das coordenadas YOLO,
sem erros sintáticos registrados. Isso não garante que as caixas ou classes
estejam corretas ou completas. A amostra visual examinada revelou caixas de
corpo e outras que incluem os terminais no Resistor Color Coding; por isso não
calculamos IoU nesse conjunto. O download Cist só ficou disponível após uma
nova tentativa de exportação.

Os nomes de 48/127 imagens de teste ResistorV1 correspondem a nomes do Eralp já
usado; no Cist, 55/56 das imagens anotadas têm nomes correspondentes. No
Resistor Color Coding, 78/80 imagens de teste compartilham o prefixo de captura
com treino/validação. Nomes e prefixos sugerem dependência de origem, mas não
provam identidade dos bytes ou da peça. O artigo HiRes também informa uso de
imagens ResistorV1 no treinamento; não tratamos os resultados como independentes.

## Comparação nas mesmas imagens

YOLO11 geral e Samu usam os checkpoints anteriores, respectivamente em 640 px
com confiança 0,25 e 0,50, seguidos pelo mesmo segmentador complementar. A
leitura é testada na imagem original e com CLAHE; nenhuma das duas foi escolhida
usando estes resultados. As variantes clássicas CIELAB e textura não usam redes
e retornam no máximo um contorno dominante. O ACA original não fornece caixa de
corpo. Nenhum modelo foi treinado com os novos exports nesta execução.

| Amostra | Critério | Clássico | YOLO11 geral + segmentador |
| --- | --- | --- | --- |
| Resistor Color Coding: 59 imagens com uma anotação | Uma detecção e valor candidato corretos | 0/59, CIELAB e textura | 32/59 original; 35/59 CLAHE |
| jbhepner: 49 imagens ligadas ao Barrettotte | Uma detecção, IoU ≥ 0,5 e valor candidato correto | 0/49, CIELAB e textura | 18/49 original; 16/49 CLAHE |
| Cist: 56 imagens com uma anotação | Uma detecção, IoU ≥ 0,5 e valor candidato correto | 0/56, CIELAB e textura | 1/56 original; 0/56 CLAHE |

Na amostra jbhepner, o contorno clássico por textura atingiu IoU ≥ 0,5 em
27/49 imagens, enquanto o YOLO11 geral teve uma detecção com IoU ≥ 0,5 em
24/49. Isso não valida o clássico em cenas com múltiplos objetos: ele emite no
máximo um candidato. Na mesma amostra, a sequência de cores foi correta em
18/49 com YOLO geral e imagem original, contra 0/49 para as variantes clássicas.
No Cist, o YOLO geral localizou 54/56 com uma detecção e IoU ≥ 0,5, mas só
acertou um valor: localizar e ler são etapas distintas.

No Resistor Color Coding, a detecção de um objeto foi contabilizada, mas não
foi exigida correspondência IoU por conta das caixas inconsistentes. Os valores
são rótulos nominais, não medições físicas. Na amostra jbhepner, o valor e a
sequência vieram do manifesto Barrettotte a partir do nome de origem. Leituras
recusadas ou ausentes entram no denominador. O decoder do ACA foi avaliado com
uma regra comum conservadora: quatro faixas, orientação metálica e primeiro
dígito não preto; isso restringe em parte as saídas da implementação original.

Os três testes incluem somente imagens de um objeto selecionadas a partir das
anotações; não validam contagem de múltiplos resistores. A inspeção não cobre
todas as possíveis falhas de anotação e as amostras podem conter a mesma peça
em fotos relacionadas. Portanto, são **resultados exploratórios**, não uma
comparação independente ou uma estimativa geral de acurácia.

## Sobre versões YOLO

A [Ultralytics informa que YOLO26 é a família mais recente lançada](https://docs.ultralytics.com/models/yolo26/).
Ela não foi treinada nem avaliada neste notebook; os números acima são do
YOLO11. Uma comparação justa requer treinar uma variante YOLO26 no mesmo treino
Samu, preservar validação/teste e comparar localização, contagem, tempo e
leitura com o mesmo segmentador e as mesmas imagens. A escolha do detector não
resolve por si a segmentação e a decodificação das faixas.
