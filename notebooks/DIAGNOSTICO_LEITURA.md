# Diagnóstico da leitura e comparação dos detectores

O resultado de leitura obtido com o YOLO26 treinado no Samu não é satisfatório. Para identificar o gargalo, comparamos novamente os detectores nas mesmas imagens e testamos a leitura com caixas de referência do corpo. O conjunto principal da proposta permanece sendo o Samu; estes datasets são complementares.

## Leitura a partir do corpo anotado

No [notebook 41 executado](41_diagnostico_recortes.ipynb), a caixa da anotação é fornecida diretamente ao segmentador complementar. A caixa é expandida em 10%, como no teste dos detectores. Isso elimina o erro da localização e usa informação que não estaria disponível durante a inferência real; é um diagnóstico, não um resultado ponta a ponta.

| Dataset | Tratamento | Valores corretos | Valores produzidos |
|---|---|---:|---:|
| jbhepner/Barrettotte | Original | 35/49 | 43/49 |
| jbhepner/Barrettotte | CLAHE | 36/49 | 45/49 |
| Cist/Eralp | Original | 1/56 | 5/56 |
| Cist/Eralp | CLAHE | 0/56 | 4/56 |

No primeiro conjunto, o leitor consegue decodificar parte significativa das imagens quando recebe o recorte do corpo. Uma inspeção visual das saídas dos modelos treinados no Samu mostra caixas que frequentemente incluem terminais longos, enquanto as referências jbhepner e Cist marcam o corpo. Essa diferença afeta o IoU e o recorte recebido pelo segmentador; a identificação de um resistor na imagem não significa, necessariamente, que seu corpo tenha sido localizado com precisão.

O Cist continua difícil mesmo com a referência: 15 dos 56 recortes têm um lado menor que 20 pixels e são recusados pelo leitor atual; em 54 dos 56 esse lado é menor que 40 pixels. A limitação inclui resolução, aparência das faixas e possíveis erros de anotação: o teste não permite atribuir cada falha a uma causa específica.

## Detector geral e combinação com reserva

No [notebook 42 executado](42_comparacao_detectores.ipynb), comparamos os três detectores já disponíveis com o mesmo limiar 0,25 e o mesmo segmentador. Também testamos uma regra: usar o YOLO11 geral e recorrer ao YOLO26 Samu somente se o geral não detectar nada.

| Sistema | Uma detecção nas 164 imagens | Valor correto original | Valor correto CLAHE |
|---|---:|---:|---:|
| YOLO11 Samu | 49/164 | 2/164 | 3/164 |
| YOLO26 Samu | 46/164 | 0/164 | 2/164 |
| YOLO11 geral | 140/164 | 51/164 | 52/164 |
| YOLO11 geral com reserva YOLO26 | 142/164 | 51/164 | 52/164 |

Ter uma detecção não garante que ela corresponda ao corpo do resistor. Entre as 105 imagens jbhepner e Cist com caixa de referência de corpo, com imagem original, o geral localizou uma caixa com IoU ≥ 0,5 em 78 e acertou simultaneamente localização e valor em 19; com reserva foram 79 e 19, respectivamente. No Resistor Color Coding, as caixas de referência são inconsistentes quanto à inclusão dos terminais, portanto os valores são contados sem exigir IoU.

O YOLO11 geral é uma referência melhor para a leitura nesta amostra, mas o próprio detector já havia sido comparado nesses dados. A combinação apresentou uma pequena melhora em contagem, sem melhora no valor, e não está validada para imagens vazias ou vários resistores. Não foi adotada como substituição de produção.

As imagens são selecionadas por anotação de uma peça e podem compartilhar origem, cena ou peça com dados de treino. Alguns rótulos são incompletos ou questionáveis, e as 17 imagens Cist com rótulos vazios foram excluídas. Esses resultados são exploratórios, não uma avaliação independente de generalização. As tabelas por imagem estão em [resultados/diagnostico-recortes](resultados/diagnostico-recortes/) e [resultados/comparacao-detectores](resultados/comparacao-detectores/).

Próximos passos: padronizar o que é uma caixa de corpo entre os datasets; separar treino, validação e teste por peça ou cena sempre que possível; desenvolver e comparar a localização do corpo com o detector geral como referência; melhorar a leitura em recortes pequenos; e medir detecção, contagem e valor em imagens independentes com múltiplos resistores e anotações verificadas.
