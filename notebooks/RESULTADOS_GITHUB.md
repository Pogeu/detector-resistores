# Testes de abordagens pesquisadas no GitHub

Execução em 5 de dezembro de 2026 na RTX 5060 da pedrogpu. O
[notebook 22 executado](22_benchmark_github.ipynb) contém o código, o protocolo
e as saídas. Os [CSVs](resultados/benchmark-github/) registram cada previsão e
os resumos. Estes testes usam recortes rotulados Barrettotte/HiRes como conjunto
complementar de leitura; o Samu permanece o conjunto principal de detecção.
Nenhum resultado abaixo mede a contagem de objetos numa imagem completa.

## Dados e protocolo

- De 693 recortes com máscaras disponíveis, 49 não tinham sequência de faixas
  explícita e 30 tinham anotações de sequência incompatíveis com o valor
  nominal. Os 79 recortes foram excluídos para manter a mesma população nas
  comparações de leitura; não foram corrigidos por suposição.
- Os quatro grupos com contradições no manifesto usado são `4B-1R2-T5`,
  `4B-1R5-T5`, `4B-1R8-T5` e `5B-1R5-T1`. Isso identifica uma inconsistência
  nas anotações usadas, não comprova qual rótulo representa a peça física.
- **Grupos reservados:** divisão existente por grupo de valor/tolerância;
  435 recortes de 54 grupos para treino, 75 de 10 grupos para validação e 104
  de 13 grupos para teste. A identidade física das peças não foi verificada.
- **Fotos de valores conhecidos:** divisão aleatória por imagem dentro de
  cada grupo com pelo menos três imagens: 463 treino, 73 validação e 73 teste.
  É uma análise exploratória: fotos da mesma peça ou cena podem estar em mais
  de uma partição. Não representa validação independente de peças novas.
- Uma auditoria SHA-256 não encontrou imagens byte a byte idênticas em mais de
  uma partição nos dois protocolos. Isso não descarta fotografias parecidas,
  versões alteradas da mesma imagem ou fotos da mesma peça.
- Checkpoints escolhidos apenas na validação, por acerto nominal; empates entre
  as redes são resolvidos pela perda de validação. Para o classificador direto,
  essa perda considera somente os valores disponíveis no treinamento.

## 1. Iluminação e reflexos

Mantivemos o segmentador complementar previamente treinado e mudamos apenas o
tratamento do recorte. A validação selecionou **imagem original**: 67/75
valores corretos; o tratamento de reflexo empatou no acerto, mas teve menor
cobertura. A tabela mostra os resultados no teste reservado de 104 recortes:

| Tratamento | Valores corretos | Acerto nominal | Cobertura |
|---|---:|---:|---:|
| Original — escolhido na validação | 67/104 | 64,4% | 103/104 |
| CLAHE | 65/104 | 62,5% | 104/104 |
| Remoção de reflexo por inpainting | 66/104 | 63,5% | 104/104 |
| Normalização de sombra | 61/104 | 58,7% | 104/104 |

As três alternativas no teste são apresentadas para transparência; não foram
usadas para escolher o tratamento. Nenhuma superou a imagem original neste
recorte de avaliação. As diferenças são pequenas e os exemplos dos mesmos
grupos podem ser dependentes. Não há demonstração de ganho geral.

## 2. Sequência de faixas e 3. valor direto

Foram treinadas duas ResNet18 por 20 épocas em cada protocolo. Uma prevê a
sequência de até cinco faixas; a outra classifica diretamente entre os valores
nominais vistos no treino. São implementações próprias inspiradas na pesquisa,
não reproduções dos modelos originais. A tolerância não é saída do modelo de
valor direto. A contagem de acertos abaixo inclui as leituras inválidas como
erros e considera apenas o valor nominal.

| Divisão | Modelo | Valores corretos | Acerto nominal |
|---|---|---:|---:|
| Grupos reservados | Segmentador anterior + imagem original | 67/104 | 64,4% |
| Grupos reservados | Rede de sequência | 9/104 | 8,7% |
| Grupos reservados | Classificador de valor direto | 0/104 | 0,0% |
| Fotos de valores conhecidos | Rede de sequência | 40/73 | 54,8% |
| Fotos de valores conhecidos | Classificador de valor direto | 28/73 | 38,4% |

Nos grupos reservados, apenas 16 dos 104 recortes tinham um valor que também
aparecia em outro grupo de treino; os 88 restantes tinham valores não vistos.
O classificador direto não consegue prever uma classe ausente do treino e
acertou 0/16 também nos recortes de valores conhecidos. A rede de sequência
acertou 5/16 conhecidos e 4/88 não vistos. Esses números são limitados pelo
pequeno número de grupos e não caracterizam todas as implementações possíveis.

O segmentador não foi comparado na divisão por fotos de valores conhecidos:
ele já havia sido treinado usando parte das imagens, e essa comparação poderia
ter vazamento. Os dois resultados de fotos acima não podem ser comparados
diretamente ao resultado de 104 recortes da divisão por grupos.

## Interpretação

Neste experimento, o pipeline de segmentação anterior permaneceu à frente nas
mesmas 104 imagens reservadas por grupo. Isso não valida o sistema completo em
imagens com múltiplos resistores nem prova que as arquiteturas pesquisadas
sejam inferiores: treinamos implementações próprias, com dados e orçamento
limitados. As fotos próprias continuam sem valores confirmados por medição ou
embalagem e não foram usadas como gabarito independente.

Os pesos dos quatro treinamentos e os resultados detalhados permanecem em
`outputs/benchmark-github/` na pedrogpu. Os arquivos originais e pesos não são
armazenados no Git. Verifique permissões e licenças antes de incorporar código
ou pesos dos repositórios externos.
