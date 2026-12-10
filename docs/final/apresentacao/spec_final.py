"""Deck final (versão curta, ~15 min): linguagem simples, poucas fórmulas.

Renderizar:  python make_slides.py spec_final.py Apresentacao_Pedro_Bastos.pdf
"""
from pathlib import Path

FIG = Path(__file__).resolve().parent / "figs"
TAPE_A = FIG / "IMG_20260920_232046.jpg"
TAPE_B = FIG / "IMG_20260920_232026.jpg"

SPEC = [
    # 1 - capa
    dict(layout="title",
         title="DETECÇÃO, CONTAGEM E LEITURA\nAUTOMÁTICA DE RESISTORES\nEM IMAGENS", title_size=108,
         names=["Pedro Nicollas Pereira Azevedo Della Torre Bastos"],
         bg_image=TAPE_B),

    # 2 - sumário
    dict(layout="summary", title="Sumário:",
         sections=[
             dict(heading="O problema",
                  bullets=["O que queremos que o computador faça.",
                           "Como se lê um resistor.",
                           "Nosso caminho: três tentativas até a solução final."]),
             dict(heading="O sistema",
                  bullets=["Como ele funciona, em quatro passos.",
                           "Como decide o valor e sabe quando duvidar."]),
             dict(heading="Resultados e conclusão",
                  bullets=["Testes com fotos novas e fotos reais.",
                           "Limitações e conclusão."]),
         ]),

    # 3 - o problema
    dict(layout="text_image_right", title="O que queremos fazer",
         paragraphs=[
             "Você tira uma **foto com vários resistores**, em qualquer posição e sobre qualquer fundo.",
             "O sistema responde **quantos resistores** há, **onde** está cada um e **qual o valor** em ohms, "
             "com a tolerância.",
             "E, quando a foto não permite ter certeza, ele **avisa** em vez de chutar um valor.",
         ],
         image=TAPE_A),

    # 4 - como se lê um resistor
    dict(layout="image", title="Como se lê um resistor", image=FIG / "codigo_cores.png",
         caption="**Figura 1**: cada cor de faixa vale um número; as duas primeiras formam o dígito, "
                 "a terceira multiplica e a última dá a tolerância."),

    # 5 - três tentativas
    dict(layout="table", title="Nosso caminho: três tentativas", header=True, table_width=1450, font=34,
         col_widths=[0.20, 0.36, 0.44],
         rows=[["Tentativa", "O que fizemos", "O que aprendemos"],
               ["1ª  OpenCV e YOLO", "Vários métodos clássicos e prontos, juntos",
                "Ótima nas nossas fotos, mas cheia de regras para cada tipo de foto"],
               ["2ª  YOLO26", "Um modelo para achar o resistor e outro para as faixas",
                "Achava bem, mas errava a contagem com vários resistores (3 de 27 cenas certas)"],
               ["3ª  Faixa por faixa", "Um detector para cada cor de faixa",
                "Dependia de rótulos de qualidade desigual e não dizia quando duvidava"]]),

    # 6 - visão geral
    dict(layout="image", title="Solução final: quatro passos", image=FIG / "passos.png",
         caption="**Figura 2**: da foto até o valor de cada resistor. Cada passo aproveita o que aprendemos nas tentativas."),

    # 7 - exemplo
    dict(layout="image", title="Um exemplo, passo a passo", image=FIG / "exemplo.png",
         caption="**Figura 3**: o resistor é achado, girado para a horizontal e suas faixas são separadas; "
                 "as cores viram o valor 5,6 kΩ ±5%."),

    # 8 - decodificação
    dict(layout="image_text", title="Probabilidade em vez de palpite", font=36,
         bullets=["Em vez de escolher uma cor por faixa, o sistema considera **todas as combinações possíveis**.",
                  "Ele usa as regras do código de cores: valores comerciais, sentido de leitura e número de faixas.",
                  "O acerto sobe de **81%** para **98%**."],
         image=FIG / "ganho.png",
         image_caption="**Figura 4**: leituras corretas em 693 imagens com as faixas marcadas à mão."),

    # 9 - confiança
    dict(layout="image_text", title="Saber quando duvidar", font=36,
         bullets=["**ok**: confiança alta. Entre os resistores marcados ok, **99%** estão certos.",
                  "**revisar**: provável, mas vale conferir.",
                  "**ilegível**: o sistema prefere não responder a chutar.",
                  "Cerca de **65%** dos resistores saem como ok."],
         image=FIG / "confianca.png",
         image_caption="**Figura 5**: 171 resistores de grupos que o sistema nunca viu."),

    # 10 - resultados
    dict(layout="table", title="Resultados em fotos novas", header=True, table_width=1450, font=36,
         col_widths=[0.66, 0.34],
         rows=[["O que testamos", "Resultado"],
               ["Contar resistores (40 cenas montadas, 276 resistores)", "40 de 40 cenas exatas"],
               ["Ler o valor em resistores de grupos inéditos (171)", "92,4% exatos"],
               ["Resistores marcados como ok", "99,1% corretos"],
               ["Tempo por foto (placa de vídeo)", "0,47 s"]]),

    # 11 - fotos reais e adaptação
    dict(layout="table", title="Fotos reais: precisamos adaptar", header=True, table_width=1450, font=34,
         col_widths=[0.50, 0.22, 0.28],
         rows=[["Teste", "Sem adaptar", "Adaptado"],
               ["Fita com 60 resistores de 470 Ω (nossas fotos)", "4–6 de 60", "53–54 de 60"],
               ["Fita, em fotos não usadas no ajuste", "—", "88–90%"],
               ["Pacote do MATLAB (38 resistores)", "15 de 38", "38 de 38 (otimista)"]]),

    # 12 - exemplos
    dict(layout="image", title="O sistema na prática", image=FIG / "qualitativo.png",
         caption="**Figura 6**: exemplos de saída (ilustrativos). Verde = ok, laranja = revisar, vermelho = ilegível."),

    # 13 - limitações
    dict(layout="text", title="Limitações e próximos passos", font=40,
         bullets=["Só resistores **axiais** de 3 a 5 faixas; SMD e 6 faixas ficam para depois.",
                  "**LEDs e capacitores** podem ser contados como resistores; peças coladas se fundem.",
                  "Em fotos de um tipo novo, é preciso **adaptar** com algumas fotos.",
                  "Parte dos valores foi conferida por nós e alguns testes repetem valores; "
                  "por isso damos mais peso aos testes com grupos inéditos.",
                  "**Próximos passos:** vídeo real e mais exemplos de \"não resistor\" para o detector."]),

    # 14 - conclusão
    dict(layout="text", title="Conclusão", font=42,
         paragraphs=[
             "Um **único sistema** conta os resistores, lê valor e tolerância e **avisa quando não tem certeza**.",
             "Contagem exata em **40 de 40** cenas, **92,4%** de leitura correta em valores inéditos e "
             "**99,1%** de acerto nos resultados marcados como ok.",
             "O modelo final já está no ar em **resistor-lens.pogeu.com**; o código, o relatório e as três "
             "tentativas estão no repositório **detector-resistores**.",
         ]),

    # 15 - referências
    dict(layout="references", title="Referências",
         refs=["AUTORES DO HIRES. HiRes: A Hierarchical Cascaded Method for Resistor Value Identification. "
               "arXiv:2606.30179, 2026.",
               "CAOILE, C. K. Automatic Resistor Value Detection Using Computer Vision and Machine Learning. "
               "*Journal of Engineering and Technology for Sustainability and Resilience*, v. 1, 2026.",
               "ZHOU, Z. et al. UNet++: A Nested U-Net Architecture for Medical Image Segmentation. *DLMIA*, 2018.",
               "JOCHER, G.; QIU, J. Ultralytics YOLO26. https://github.com/ultralytics/ultralytics, 2026.",
               "IEC 60062:2016. Marking codes for resistors and capacitors.",
               "ARAUJO, G. M. Processamento de dados visuais utilizando deep learning. Vídeo, 2026."]),

    # 16-17 - encerramento
    dict(layout="thanks", title="OBRIGADO!"),
    dict(layout="logo"),
]
