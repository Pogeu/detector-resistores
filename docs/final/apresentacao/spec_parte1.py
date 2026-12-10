"""Parte 1 do deck final (problema, estado da arte e método). Concatenada em spec_final.py."""
from pathlib import Path

IMG = Path(__file__).resolve().parent / "figs"
FIG = Path(__file__).resolve().parent / "figs"
TAPE_A = IMG / "IMG_20260920_232046.jpg"
TAPE_B = IMG / "IMG_20260920_232026.jpg"

PARTE1 = [
    dict(layout="title",
         title="DETECÇÃO, CONTAGEM E LEITURA\nAUTOMÁTICA DE RESISTORES\nEM IMAGENS", title_size=108,
         names=["Pedro Nicollas Pereira Azevedo Della Torre Bastos"],
         bg_image=TAPE_B),

    dict(layout="summary", title="Sumário:",
         sections=[
             dict(heading="Problema e estado da arte",
                  bullets=["Escopo da proposta e código de cores IEC 60062.",
                           "As três abordagens testadas anteriormente.",
                           "Diagnóstico: por que o valor errava."]),
             dict(heading="Sistema proposto",
                  bullets=["Detecção YOLO26 em blocos e segmentação de faixas.",
                           "Leitura em duas passadas e extração de faixas.",
                           "Decodificação probabilística e confiança calibrada.",
                           "Adaptação de domínio e extensão para vídeo."]),
             dict(heading="Avaliação e conclusão",
                  bullets=["Dados, protocolos e benchmarks RB-1 a RB-5.",
                           "Resultados, ablações e limitações.",
                           "Conclusão e trabalhos futuros."]),
         ]),

    dict(layout="section", title="Problema e estado\nda arte"),

    dict(layout="text_image_right", title="O que a proposta prometia",
         paragraphs=[
             "**Entrada:** uma foto com vários resistores axiais, em qualquer orientação, fundo e iluminação.",
             "**Saída:** número de resistores, posição de cada um e o **valor em ohms com a tolerância**, "
             "por exemplo *R1 - 470 Ω ±5%*.",
             "**Critérios:** contagem exata, precisão e revocação da localização, exatidão de valor e "
             "tolerância, tempo por imagem e **sinalizar a baixa confiança** em vez de forçar um valor.",
         ],
         image=TAPE_A),

    dict(layout="table", title="Código de cores (IEC 60062)", header=True, table_width=1450, font=34,
         col_widths=[0.22, 0.14, 0.34, 0.30],
         rows=[["Cor", "Dígito", "Multiplicador", "Tolerância"],
               ["Preto / marrom", "0 / 1", "×1 / ×10", "— / ±1%"],
               ["Vermelho / laranja", "2 / 3", "×100 / ×1 k", "±2% / —"],
               ["Amarelo / verde", "4 / 5", "×10 k / ×100 k", "— / ±0,5%"],
               ["Azul / violeta", "6 / 7", "×1 M / ×10 M", "±0,25% / ±0,1%"],
               ["Cinza / branco", "8 / 9", "— / —", "±0,05% / —"],
               ["Dourado / prata", "—", "×0,1 / ×0,01", "±5% / ±10%"]]),

    dict(layout="table", title="As três abordagens testadas anteriormente", header=True, font=34,
         col_widths=[0.20, 0.42, 0.38],
         rows=[["Abordagem", "Técnicas", "Fragilidade observada"],
               ["Principal", "OpenCV, YOLO, decodificador HiRes, CNN Caoile, porte do MATLAB",
                "Vários caminhos específicos (modo fita, porte do MATLAB); sem confiança calibrada"],
               ["Notebooks", "YOLO26, segmentação de faixas, bases Samu e jbhepner",
                "Contagem em cenas com vários resistores: 3/27"],
               ["PS2", "Samu v2 e Jaymark em YOLO26; reprodução do HiRes",
                "Valor testado em recortes isolados; sem confiança calibrada"]]),

    dict(layout="text", title="Diagnóstico: onde o valor errava",
         bullets=["**Vazamento** no teste do HiRes: os 60 grupos de teste aparecem no treino da segmentação.",
                  "**Direção ambígua** em 5 faixas: ler da esquerda ou da direita muda o valor.",
                  "**Cor do domínio**: marrom escuro da fita lido como vermelho.",
                  "**Sem confiança**: o sistema sempre devolvia um valor, mesmo duvidoso.",
                  "**Reprodução do HiRes:** 89 de 106 imagens corretas (84,0%)."]),

    dict(layout="section", title="Sistema proposto"),

    dict(layout="image", title="Visão geral do sistema", image=FIG / "pipeline.png",
         caption="**Figura 1**: detecção, segmentação de faixas em duas passadas e decodificação probabilística."),

    dict(layout="text", title="Detecção e contagem",
         bullets=["**YOLO26s**, classe única, treinado com 14,7 mil imagens de cinco fontes.",
                  "**Inferência em blocos** de 1024 px com sobreposição e supressão de duplicatas.",
                  "A **contagem** é o número de caixas aceitas com confiança ≥ 0,20.",
                  "Cada caixa segue para o leitor de faixas."]),

    dict(layout="image", title="Exemplo passo a passo", image=FIG / "example_hires.png",
         caption="**Figura 2**: recorte, 1ª passada, eixo, vista alinhada, 2ª passada e valor decodificado."),

    dict(layout="text", title="Segmentação de faixas",
         bullets=["**UNet++** com codificador **EfficientNet-b2**, 13 classes (fundo, corpo, 11 cores).",
                  "**1ª passada** no recorte: estima o eixo por PCA e votos das faixas.",
                  "**2ª passada** na vista alinhada na horizontal, com **flip** na inferência.",
                  "A janela de **1,9×** a extensão das faixas deu o melhor equilíbrio de escala."]),

    dict(layout="text", title="Decodificação probabilística",
         paragraphs=[
             "Em vez do *argmax* de cada faixa, soma-se sobre as **atribuições de cores** plausíveis:",
             "**P(valor) ∝ Σ  P(cores) · prior(série E) · prior(magnitude) · prior(geometria)**",
             "com hipóteses de **3, 4 ou 5 faixas** e as duas direções de leitura.",
             "Saem o valor mais provável, sua **probabilidade** e as alternativas.",
         ]),

    dict(layout="text", title="Confiança, adaptação e vídeo",
         bullets=["**Status:** *ok* (≥ 0,80), *revisar* (≥ 0,35) ou *ilegível*.",
                  "**Adaptação de domínio:** fotos com valor conhecido geram pseudo-rótulos de máscara.",
                  "**Vídeo:** rastreia cada resistor e acumula log-probabilidades entre quadros.",
                  "**CLI:** *ler*, *video*, *cores* e *codificar*."]),
]
