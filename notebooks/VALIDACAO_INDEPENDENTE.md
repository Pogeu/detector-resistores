# Preparação da validação independente

Objetivo: testar o fluxo completo em **imagens estáticas de resistores axiais
separados**, com caixas e, quando houver evidência, valor nominal e tolerância
por peça. Não há dados próprios confirmados disponíveis neste momento.
O trabalho atual segue com os datasets existentes; esta coleta fica como
possibilidade futura, sem ser necessária para executar a validação disponível.

1. Reunir fotos novas de cenas e peças que não tenham participado do treino ou
   das escolhas de validação. Registrar o mesmo `component_id` para uma mesma
   peça em fotos diferentes e o mesmo `scene_id` para a mesma cena. A identidade
   precisa ser conhecida, não inferida apenas por aparência ou hash.
2. Anotar uma caixa por peça de forma independente das previsões do detector.
   Registrar sequências e valores apenas quando houver referência; usar `null`
   nos campos desconhecidos. O notebook 06 valida limites das caixas e separa
   grupos conectados por cena ou peça antes de medir o desempenho.
3. Informar a evidência: `embalagem`, `instrumento_e_nominal`, `visual` ou
   `null` em `verificacao_valor` e `verificacao_tolerancia`. O instrumento mede
   resistência real; o nominal precisa ser confirmado também para usar
   `instrumento_e_nominal`. `visual` é referência provisória, não confirmada.
4. Usar `RESISTOR_OWN_PREDICTIONS` para apontar para um JSONL de previsões com
   ID da imagem e objetos contendo `bbox` e `valor_candidato`. O notebook 27
   calcula contagem e associação por IoU e só conta como valores confirmados
   referências com evidência. Os campos de candidatos vindos do notebook 19
   usam `caixa`; convertê-los para `bbox` ao preparar o arquivo de avaliação.
   Alternativamente, o notebook 28 executa o detector e gera as previsões a
   partir do arquivo de anotações, sem salvar as fotos. A configuração e os
   hashes dos pesos e da divisão de validação são conferidos antes da análise.
5. Fixar modelo e limiares antes do teste. Medir contagem, precisão/recall de
   caixas, acerto de valor, tolerância, cobertura e recusas; incluir falhas de
   detecção no denominador de valores conhecidos. Não escolher modelo com base
   no teste reservado.

Exemplo **de formato, com dados fictícios** para `anotacoes.jsonl` do notebook
06. `split` é adicionado pela divisão; mantenha todos os campos de evidência:

```json
{"id":"exemplo-01","image":"exemplo-01.jpg","scene_id":"cena-01","objects":[{"component_id":"peca-01","bbox":[100,50,240,105],"bands":["yellow","violet","brown","gold"],"ohms":470,"tolerance_percent":5,"orientation":"esquerda-direita","verificacao_valor":"embalagem","verificacao_tolerancia":"embalagem"}]}
```

Sem esse conjunto, os resultados existentes permanecem exploratórios. Testes
de código com dados sintéticos comprovam apenas a lógica da avaliação.

O notebook 28 procura por padrão `data/inputs/proprias/anotacoes.jsonl` em
`RESISTOR_DATA_ROOT`. Também aceita `RESISTOR_INDEPENDENT_ANNOTATIONS` com o
caminho de outro JSONL; suas imagens devem estar na mesma pasta ou em uma
subpasta, e o campo `image` deve conter um caminho relativo. Adicione
`bbox_source: "manual_independente"` quando a caixa tiver sido feita sem olhar
as previsões. O resultado em `outputs/validacao-propria` inclui somente
metadados e candidatos, não as fotografias, e não deve ser enviado ao Git sem
revisão de privacidade. A detecção de cópias por hash não prova que cenas ou
peças diferentes sejam independentes.
