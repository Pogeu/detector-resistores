# Testes de abordagens pesquisadas no GitHub

Resultados atualizados após a auditoria dos rótulos e reexecução do
[notebook 22](22_benchmark_github.ipynb) na RTX 5060 da pedrogpu. Os
[CSVs por imagem](resultados/benchmark-github/) e resumos foram substituídos
pelos resultados atuais. O experimento usa recortes Barrettotte/HiRes como
conjunto complementar de leitura; o Samu permanece o conjunto principal de
**detecção**. Nenhuma métrica deste documento mede contagem em imagem completa.

## Correção do manifesto e partições

A auditoria no [notebook 23](23_auditoria_rotulos.ipynb) identificou que o
conversor truncava valores decimais: 1,2 Ω, por exemplo, era consultado na
chave de 1 Ω. Foram corrigidas **170 sequências em 17 grupos**, com base nas
chaves exatas dos JSONs originais. Isso não é uma medição das peças. A tabela
de origem para `4B-1R-T5` começa em preto e foi sinalizada para inspeção; nove
recortes desse grupo foram excluídos do experimento de sequência. Nas 693
imagens disponíveis, nenhuma sequência continua ausente após a correção.

No protocolo de **grupos reservados**, os 684 recortes restantes foram divididos
em 478 de treino, 94 de validação e 112 de teste por valor/tolerância. No
protocolo exploratório de **fotos com valores conhecidos**, 678 recortes de
grupos com imagens suficientes foram divididos em 512, 83 e 83. A segunda
partição pode conter fotos da mesma peça ou cena em treino e teste. Mesmo na
primeira, não há confirmação de identidade física nem de independência total.

Os pesos foram escolhidos apenas pela validação, com perda de validação como
desempate. Para valor direto, a perda é calculada somente nas classes que o
modelo conhece. Todos os resultados são exploratórios porque parte deste teste
já havia sido consultada e as origens físicas não estão auditadas.

## Iluminação e reflexos

O mesmo segmentador complementar foi usado em todos os casos. A validação
escolheu a imagem original. No teste de 112 recortes:

| Tratamento | Valores corretos | Acerto | Leituras emitidas |
|---|---:|---:|---:|
| Original — selecionado na validação | 74/112 | 66,1% | 111/112 |
| CLAHE | 72/112 | 64,3% | 111/112 |
| Remoção de reflexos | 73/112 | 65,2% | 112/112 |
| Normalização de sombras | 68/112 | 60,7% | 112/112 |

Os demais métodos são exibidos por transparência, sem seleção pelo teste. A
comparação de uma segunda passagem de segmentação está no
[relatório integrado](RESULTADOS_INTEGRADOS.md).

## Sequência e valor direto

Foram treinadas duas ResNet18 por 20 épocas em cada protocolo. Uma prevê até
cinco cores e outra classifica diretamente valores nominais vistos no treino.
São implementações próprias inspiradas nos projetos pesquisados, sem copiar suas
arquiteturas. Recusas e leituras inválidas contam como erros. O classificador
direto não produz sequência de faixas ou tolerância.

| Divisão | Modelo | Valores corretos | Acerto |
|---|---|---:|---:|
| Grupos reservados | Segmentador anterior, imagem original | 74/112 | 66,1% |
| Grupos reservados | Rede de sequência | 12/112 | 10,7% |
| Grupos reservados | Classificador de valor direto | 0/112 | 0,0% |
| Fotos de valores conhecidos | Rede de sequência | 57/83 | 68,7% |
| Fotos de valores conhecidos | Classificador de valor direto | 33/83 | 39,8% |

Na divisão por grupos, 24 dos 112 recortes tinham um valor presente em outro
grupo de treino e 88 tinham valores não vistos. O modelo direto não consegue
emitir classes não treinadas e acertou 0/24 dos conhecidos; a rede de sequência
acertou 8/24 conhecidos e 4/88 não vistos. O segmento de valores conhecidos
por foto não foi comparado com o segmentador antigo, que pode ter treinado em
algumas dessas mesmas imagens.

O relatório anterior utilizava 104 imagens e excluía 30 sequências contraditórias
que eram consequência do erro de conversão. Não compare diretamente os números
antigos com os atuais: o conjunto e os rótulos mudaram. Os pesos e dados pesados
estão em `outputs/benchmark-github/` na pedrogpu; não são enviados ao Git.
