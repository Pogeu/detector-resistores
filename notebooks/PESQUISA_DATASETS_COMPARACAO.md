# Datasets candidatos para comparar leitura clássica e redes

Pesquisa das páginas públicas em 6 de dezembro de 2026. O dataset principal
da proposta permanece o Samu. Nenhum dos exports abaixo foi baixado ou auditado
nesta pesquisa; quantidades e categorias são as divulgadas pelas fontes.
Listas de classes no projeto não demonstram que todas elas aparecem juntas ou
que as anotações são completas em uma imagem específica.

**Atualização posterior:** os sete exports foram baixados e auditados; veja
[RESULTADOS_DATASETS_EXTRAS.md](RESULTADOS_DATASETS_EXTRAS.md). Em particular,
o export ResistorV1 v7 tem apenas classes de faixas, apesar da lista geral do
projeto. As limitações e sobreposições encontradas estão no relatório atualizado.

## Candidato prioritário: ResistorV1

[Resistor value training, projeto](https://universe.roboflow.com/resistorv1/resistor-value-training)
e [versão 7](https://universe.roboflow.com/resistorv1/resistor-value-training/dataset/7).
A página do projeto apresenta 1.268 imagens e 60 classes, incluindo resistor,
cores das faixas e classes de valores nominais. A versão 7 informa 2.622
imagens no export, com 2.241/254/127 para treino/validação/teste. São
contagens diferentes: imagens do projeto e imagens de uma versão exportada.
Licença declarada: CC BY 4.0; preservá-la junto com a atribuição e conferir a
proveniência dos arquivos.

A página lista formatos YOLO e COCO. Ainda é necessário conferir, nos arquivos
baixados, quais imagens têm simultaneamente caixa do corpo, caixas de todas as
faixas, classe de valor e associação inequívoca entre cada faixa e resistor.
Uma lista global de classes não garante cobertura em todas as instâncias.
Tolerância explícita, orientação e rótulo independente de medição não foram
confirmados. Em versões exportadas pode haver recortes ou redimensionamento;
essa distinção interfere em contagem de cenas inteiras e leitura de cores.

**Possível vazamento:** o [artigo HiRes, seção 3.2](https://arxiv.org/html/2606.30179v1)
informa que usou 800 imagens do ResistorV1 para treinar/validar a segmentação.
O segmentador HiRes já foi usado no projeto. Não tratar o ResistorV1 como teste
independente desse peso sem auditar sobreposições de imagens, recortes, fonte,
peça e divisão, ou obter confirmação documental dos autores.

**Metadados contraditórios:** a versão 7 se chama `Final_No_Augmentation`, mas
a mesma página registra três saídas por exemplo de treino e rotação de 90°.
Verificar o export e agrupar por imagem/cena original antes de dividir o conjunto.

## Outra fonte para valor e localização

[Resistor Color Coding](https://universe.roboflow.com/resistor-color-code/resistor-color-coding)
declara segmentação de instâncias e 6.994 imagens no projeto; sua lista contém
classes com valores em ohms. A página apresenta nomes de classe duplicados ou
ambíguos, por exemplo grafias variantes de 1,8 kΩ e `2 1k ohms`. Exige auditoria
das máscaras, unidades, atribuição por instância e possíveis duplicatas. Não
confirmei anotação separada de cada cor ou de tolerância. CC BY 4.0 declarado.

[Resistor Value Determination](https://universe.roboflow.com/resistor-color-code/resistor-value-determination)
é outro candidato: declara 296 imagens no projeto e segmentação semântica,
com classes de cores, resistor e alguns valores. A lista contém grafias
inconsistentes como `Broan`, `Brown` e `resitor`, e não comprova que todos os
rótulos necessários coexistam em cada cena. Segmentação semântica não associa
automaticamente pixels a resistores individuais quando há mais de um objeto.
O export precisa ser examinado; CC BY 4.0 declarado.

## Complementos de faixas

- [jbhepner — Resistor and Band Detection](https://universe.roboflow.com/jbhepner/resistor-and-band-detection)
  declara 1.285 imagens no projeto e classes para corpo de resistor e cores.
  A [versão 5](https://universe.roboflow.com/jbhepner/resistor-and-band-detection/dataset/5)
  declara 2.551 arquivos exportados, redimensionamento e augmentação; não são
  2.551 cenas independentes. Valor, tolerância e associação das faixas a cada
  corpo precisam de verificação. CC BY 4.0 declarado.
- [Jaymarks v2](https://universe.roboflow.com/jaymarks-workspace/resistor-and-band-detection-cloe1/dataset/2)
  já foi pesquisado no projeto; indica 1.285 imagens e faixas, sem classe de
  corpo na página. O tamanho e nomes de classes são semelhantes ao jbhepner:
  tratar a origem comum como hipótese e verificar duplicatas antes de somá-los.
  O notebook 09 registra uma tentativa bloqueada por falta de chave; isso não
  prova que o conjunto esteja disponível no ambiente atual.
- [ResistorAI — Band Detection](https://universe.roboflow.com/resistorai/band-detection)
  anuncia segmentação de instâncias para 1.603 imagens no projeto, mas somente
  uma classe genérica de faixa. Útil para localização de faixas; a página não
  informa a cor ou o valor por instância. CC BY 4.0 declarado.
- [cist — Resistor Detection 02](https://universe.roboflow.com/cist-osgtu/resistor-detection-02)
  lista 728 imagens e classes de valores/cores, inclusive nomes como `100R_1-4W`
  que se parecem com o Eralp já utilizado. Investigar origem e duplicatas antes
  de considerá-lo novo ou independente. CC BY 4.0 declarado.

## Protocolo recomendado

1. Baixar um export autorizado, salvar versão, URL, licença e hashes e
   inspecionar uma amostra das anotações e das imagens.
2. Auditar duplicatas exatas e semelhantes contra todos os conjuntos de treino,
   inclusive fontes dos pesos de terceiros. Separar por peça física, cena e
   captura quando essa informação existir; caso contrário declarar a limitação.
3. Congelar imagens de teste e parâmetros antes da execução. Não usar valores
   de referência para localizar faixas ou escolher a leitura de um método.
4. Verificar manualmente caixas de corpo e associação das faixas, ordem e
   tolerância; conservar `desconhecido` onde a fonte não os fornece. Uma classe
   de valor é nominal e não comprova medição elétrica.
5. Rodar todos os métodos nas mesmas imagens, sem dar localização manual só a
   um deles. Registrar contagem exata, localização com IoU, sequência, valor e
   tolerância por instância, falsos positivos, falhas e recusas no denominador.
   Comparar também a leitura no mesmo recorte manual como teste separado.
6. Relatar por grupos, ambientes e intervalos de confiança, além de cenas com
   múltiplos resistores se houver referências completas. Sem essa auditoria,
   não apresentar o conjunto como teste perfeito ou independente.
