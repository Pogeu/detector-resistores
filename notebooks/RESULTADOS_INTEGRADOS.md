# Auditoria, detecção e leitura integradas

Experimentos executados na RTX 5060 da pedrogpu, com os notebooks
[23](23_auditoria_rotulos.ipynb), [24](24_avaliacao_integrada.ipynb),
[25](25_melhoria_segmentacao.ipynb), [26](26_avaliacao_externa_exploratoria.ipynb)
e [27](27_validacao_independente.ipynb). Os CSVs e resumos estão em
`resultados/auditoria-rotulos`, `resultados/integrado-atual`,
`resultados/melhoria-segmentacao` e `resultados/eralp-externo-exploratorio`.
As imagens e os pesos permanecem fora do Git.

A avaliação posterior da configuração congelada com as bases existentes está
em [RESULTADOS_VALIDACAO.md](RESULTADOS_VALIDACAO.md).

## Auditoria dos rótulos

O conversor consultava `str(int(valor))` na tabela de cores Barrettotte:
valores como 1,2 Ω eram procurados sob a chave `1`. A correção usa o valor exato
e recupera as sequências fornecidas nos JSONs originais, sem deduzi-las pelo
resultado do detector. Foram atualizados **170 registros, de 17 grupos**, dos
quais 130 tinham sequência ausente; o manifesto tem 1.270 registros.

A sequência original do grupo `4B-1R-T5` começa com preto. Ela foi preservada
como anotação da fonte e marcada para inspeção, sem presumir a sequência física.
O notebook 22 exclui os nove recortes desse grupo no experimento de sequência;
os resultados anteriores ao conserto estão superados por sua reexecução.
O teste `tests/test_prepare_manifests.py` verifica valores decimais de quatro e
cinco faixas e preserva o comportamento para um valor inteiro.

## Samu: contagem, caixas e candidatos

O detector treinado no Samu usou o limiar 0,50 já escolhido na validação e
IoU ≥ 0,5 para associação um a um, na partição de teste existente:

| Medida | Resultado |
|---|---:|
| Imagens de teste | 1.478, sendo 489 positivas |
| Contagem exata em todas as imagens | 96,8% |
| Contagem exata nas positivas | 90,8% |
| Caixas associadas / caixas de referência | 469/604 |
| Precisão de caixas | 99,2% |
| Recall de caixas | 77,6% |
| Caixas falsas / não detectadas | 4 / 135 |

A contagem pode estar correta quando uma caixa está mal localizada: por isso,
contagem exata e recall de localização respondem a perguntas diferentes.
O leitor emitiu candidatos em **252/469 caixas associadas** com a passagem
original e **259/469** com a segunda passagem. A maior cobertura não prova
maior precisão. O Samu não fornece valores nominais nas anotações usadas;
**não há acurácia de resistência para esse conjunto**. Os candidatos continuam
com status `revisar`.

## Segunda passagem na segmentação

O notebook 25 comparou, com o mesmo checkpoint, resolução 256 ou 384, voto em
rotações, retirada de pequenos componentes e uma segunda segmentação na região
encontrada pela primeira. A validação de 94 recortes selecionou a **segunda
passagem**: 90/94 valores corretos, contra 83/94 da passagem original.

No teste exploratório de 112 recortes, a passagem original acertou **74/112**
valores nominais e a segunda **79/112**: cinco acertos adicionais e nenhuma
perda nessa comparação pareada. A tolerância passou de **97/112** para
**103/112**. Não é um novo teste independente: o conjunto já havia sido
consultado em experimentos anteriores e as peças físicas não foram auditadas.

O recall de branco na máscara de teste passou de aproximadamente **4,3% para
8,2%**, ainda baixo; a precisão de cinza ficou abaixo de 50% em ambos os casos.
As métricas usam pixels na resolução das imagens originais e seus suportes
estão no CSV. Cores sem pixels de referência não têm recall calculável.

## Efeito nos recortes do detector

No teste de 112 imagens Barrettotte/HiRes com uma peça nominal, usamos cobertura
de pelo menos 80% da máscara de faixas apenas como **indicador auxiliar**, pois
não há caixa manual de corpo. O detector Samu teve contagem exata em 4/112 e
quatro candidatos corretos associados, tanto antes como depois da segunda
passagem. O detector geral antigo teve contagem exata em 27/112; apenas uma
caixa atingiu a cobertura auxiliar, e um valor associado foi correto em ambas
as passagens. Com exigência conjunta de contagem exata, cobertura e valor,
os resultados foram 4/112 e 0/112, respectivamente.

Essas configurações são específicas: Samu 640/0,50 e geral 960/0,25. O detector
geral pode ter histórico de treino sobreposto; a cobertura de faixas não é
IoU de corpo. O ganho em recortes previamente localizados **não se traduziu em
ganho mensurável nesse teste integrado**. Por isso, a segunda passagem permanece
uma alternativa experimental, sem substituir automaticamente a configuração
anterior.

## Amostra externa exploratória de Eralp

O notebook 26 escolheu até cinco imagens por classe: **185 imagens de 37
pastas e 32 valores nominais**, removendo 203 IDs usados em avaliações Eralp
anteriores e hashes idênticos aos conhecidos dos conjuntos de segmentação e
amostras anteriores. Nenhuma duplicata exata adicional foi encontrada. Hash
não detecta recortes, fotos quase iguais ou a mesma peça física. As caixas dos
objetos não foram anotadas independentemente e o histórico do peso geral não
foi auditado; portanto, esta é uma amostra externa **exploratória**, não uma
validação independente. O valor nominal vem da pasta da fonte.

| Detector | Contagem igual a 1 | Valores candidatos corretos | Contagem e valor com 2ª passagem |
|---|---:|---:|---:|
| Samu | 5/185 | 0/185 | 2/185 |
| Geral antigo | 179/185 | 48/185 | 48/185 |

Assume-se uma peça por imagem. Sem caixa de referência, o valor não é validado
quanto à associação com a peça e pode haver erros na própria fonte. Os resultados
mostram que o detector Samu não transferiu bem para esta amostra; não comprovam
qualidade generalizada do detector geral.

## Validação independente ainda pendente

Não há anotações próprias confirmadas por embalagem ou medição com valor nominal
confirmado disponíveis nesta execução. O notebook 27 testa as regras de cálculo
com exemplos sintéticos e permanece pronto para dados reais; exemplos
sintéticos não são resultado de desempenho. O procedimento está em
[VALIDACAO_INDEPENDENTE.md](VALIDACAO_INDEPENDENTE.md). Fotos de fitas densas
permanecem fora do escopo principal da proposta.
