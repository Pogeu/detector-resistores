# Ensaio clássico e comparação com redes

O [notebook 33](33_classico_sem_modelo.ipynb) compara o método clássico
compatível com o pacote MATLAB, implementado em OpenCV, com o detector geral
e o segmentador complementar. O método clássico utiliza HSV, limiares,
morfologia e componentes conectados; não carrega pesos nem usa rede neural.
O cálculo de contagem e valor é conjunto, sem verificar a posição da caixa.

Na execução registrada, a câmera de índice 2 não abriu. Por isso foi usada a
fotografia `F7078669-01.png`, com uma peça identificada visualmente como 1 kΩ.
O método clássico contou uma peça e leu laranja, marrom e vermelho (3,1 kΩ).
O detector geral a 640 contou uma peça, mas não conseguiu decodificar o valor.
Essa imagem é diferente da captura de câmera do notebook 32.

Em dez recortes `4B-1K-T5` do Barrettotte, cuja pasta informa uma peça de 1 kΩ
por imagem, obteve-se:

| Método | Contagem correta | Contagem e valor corretos |
| --- | ---: | ---: |
| Clássico MATLAB compatível | 1/10 | 0/10 |
| YOLO geral 640 + segmentador complementar com CLAHE | 4/10 | 4/10 |

É uma amostra pequena de um único valor, já utilizada no projeto e sem garantia
de independência entre peças, cenas ou treino. As imagens são recortes e não
têm caixa de corpo validada: a contagem sozinha não comprova localização.
Não representa desempenho para imagens variadas ou para vídeo. Não houve
ajuste de parâmetros a partir desses resultados.

Na captura anterior da câmera, o usuário confirmou marrom, preto e vermelho:
valor nominal de 1 kΩ. O modelo de 640 havia retornado marrom, preto, laranja
e dourado, indicando 10 kΩ. A tolerância depende da confirmação da quarta
faixa e não foi medida.

Próximas melhorias a testar: obter quadros mais nítidos e iluminação difusa;
comparar a leitura com e sem normalização; retificar o corpo pelo eixo;
identificar faixas pela posição e área antes de classificar as cores; e marcar
resultados como revisão quando os métodos discordarem. Avaliar isso em imagens
novas com valores anotados separadamente, sem calibrar no conjunto de teste.

## Comparação em um quadro da câmera USB

No [notebook 35](35_comparacao_camera_usb.ipynb), as duas abordagens receberam
o mesmo quadro de 640 × 480 da câmera USB, que estava no índice 1. A cena
continha um resistor. O usuário confirmou anteriormente marrom, preto e
vermelho, correspondentes a 1 kΩ; uma faixa dourada também está visível, mas
nenhuma medição elétrica foi informada.

O método clássico contou uma peça e retornou 1 kΩ a partir de **preto, marrom,
laranja**. O resultado numérico decorre de `01 × 1000`: a primeira faixa preta
e as outras cores não correspondem à referência. Não é uma leitura correta.
O detector geral em 640 contou uma peça; a leitura com CLAHE falhou, a imagem
original produziu 10 kΩ e o segmentador HiRes produziu 100 Ω. A 960, o detector
geral gerou três caixas para a mesma peça; duas leituras na imagem original
produziram 1 kΩ, mas a contagem ficou incorreta. O detector Samu em 640 contou
uma peça, sem leitura decodificada. Essas saídas foram marcadas para revisão.

Trata-se de um único quadro, sem medição elétrica nem teste independente.
A fotografia não foi incluída no repositório. O teste evidencia a necessidade
de tratar caixas duplicadas e validar a sequência de cores, além de examinar a
influência do recorte e da correção de iluminação antes de alterar o método.
