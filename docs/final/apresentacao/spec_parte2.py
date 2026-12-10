"""Parte 2 do deck final (dados, resultados, conclusão, referências). Concatenada em spec_final.py."""
from pathlib import Path

FIG = Path(__file__).resolve().parent / "figs"

# RB-5 (preenchido com os resultados finais)
RB5 = dict(
    zero_top1="15/38", zero_top3="35/38", zero_ok="6/8",
    cv_top1="38/38", cv_top3="38/38", cv_ok="38/38",
)

PARTE2 = [
    dict(layout="section", title="Dados e resultados"),

    dict(layout="table", title="Protocolos de avaliação", header=True, table_width=1450, font=36,
         col_widths=[0.12, 0.60, 0.28],
         rows=[["Teste", "O que mede", "Tamanho"],
               ["RB-1", "Teste oficial do HiRes (com vazamento de grupos)", "106 imagens"],
               ["RB-2", "Recortes de grupos nunca vistos no treino", "171 imagens"],
               ["RB-3", "Cenas sintéticas com 4 a 12 resistores", "40 cenas, 276 peças"],
               ["RB-4", "Fotos reais em fita, todos 470 Ω ±5%", "4 fotos, 60 peças"],
               ["RB-5", "Pacote de imagens do MATLAB com distratores", "16 imagens, 39 peças"]]),

    dict(layout="table", title="Detector: robusto entre fontes de dados", header=True, font=36,
         col_widths=[0.36, 0.16, 0.16, 0.16, 0.16],
         rows=[["Detector", "mAP50 agregado", "Contagem agregado", "mAP50 HiRes", "Contagem HiRes"],
               ["Este trabalho (YOLO26s)", "0,724", "91,7%", "0,984", "99,4%"],
               ["ps2 (YOLO26n)", "0,885", "89,1%", "0,284", "72,8%"],
               ["HiRes (YOLOv8n)", "0,294", "74,2%", "0,987", "99,4%"],
               ["master (YOLO11n)", "0,397", "62,7%", "0,977", "96,1%"]]),

    dict(layout="table", title="Leitura de valor e tolerância", header=True, font=36,
         col_widths=[0.34, 0.14, 0.26, 0.26],
         rows=[["Teste", "n", "Exatos [IC 95%]", "Precisão em ok"],
               ["RB-1 HiRes (vazamento)", "106", "96,2% [90,7–98,5]", "100% (cob. 60%)"],
               ["RB-2 grupos inéditos", "171", "92,4% [87,4–95,5]", "99,1% (cob. 65%)"],
               ["RB-3 cenas sintéticas", "276", "92,4% [88,6–95,0]", "98,3% (cob. 64%)"],
               ["Reprodução do HiRes (RB-1)", "106", "84,0%", "—"]]),

    dict(layout="text", title="Uma janela maior piorava a leitura",
         bullets=["**2,6×** a extensão das faixas: **76,0%** no RB-2, abaixo da passada única (93,6%).",
                  "O resistor encolhe na vista alinhada e a rede vê **faixas extras** nas pontas.",
                  "**1,9×**: recuperou 29 dos 33 casos, sem perder acertos.",
                  "Na validação: 2,6× → 76,1%, 1,9× → 92,0%, 1,6× → 93,2%."]),

    dict(layout="image", title="Decodificação probabilística", image=FIG / "oracle.png",
         caption="**Figura 3**: com máscaras reais (693 imagens), o argmax acerta 81,4% e o decodificador completo 97,7%."),

    dict(layout="table", title="Ablações no RB-2 (171 recortes inéditos)", header=True, table_width=1450, font=36,
         col_widths=[0.52, 0.16, 0.16, 0.16],
         rows=[["Variante", "Exatos", "ECE", "Precisão em ok"],
               ["Completo (2 passadas, flip)", "92,4%", "0,120", "99,1%"],
               ["Uma passada", "93,6%", "0,136", "97,3%"],
               ["Sem flip", "92,4%", "0,114", "98,2%"],
               ["Sem prior geométrico", "85,4%", "0,083", "99,1%"],
               ["Sem prior de séries E", "90,1%", "0,117", "99,1%"],
               ["Sem os dois priors", "83,6%", "0,082", "99,1%"]]),

    dict(layout="text", title="Duas passadas: decisivas em cenas",
         bullets=["Em **recortes justos** (RB-2) uma e duas passadas empatam: 93,6% e 92,4%.",
                  "Em **cenas** (RB-3) o recorte do detector corta ou inclina o resistor:",
                  "**83,3%** com uma passada contra **92,4%** com duas.",
                  "Contagem: **40 de 40 cenas** exatas, precisão e revocação 1,00."]),

    dict(layout="image", title="Confiança calibrada e abstenção", image=FIG / "calibracao_rb2.png",
         caption="**Figura 4**: com confiança ≥ 0,80 (ok) a exatidão é 99,1% com 65% de cobertura; o resto vai para revisão."),

    dict(layout="table", title="Fotos reais em fita: 60 resistores de 470 Ω", header=True, table_width=1450, font=36,
         col_widths=[0.46, 0.135, 0.135, 0.135, 0.135],
         rows=[["Modelo", "Foto 1", "Foto 2", "Foto 3", "Foto 4"],
               ["Contagem do detector (15)", "15", "15", "15", "14"],
               ["Sem adaptação (std / all)", "1/0", "1/3", "2/3", "0/0"],
               ["Adaptado, leave-one-photo-out", "15", "10", "15", "13"],
               ["Adaptado, leave-one-scene-out", "15", "10", "15", "14"],
               ["Adaptado, todas as fotos", "15", "12", "15", "14"]]),

    dict(layout="text", title="Adaptação de domínio com poucas fotos",
         bullets=["Sem adaptação: **4 a 6 de 60** certos, e as leituras *ok* estavam erradas.",
                  "Com pseudo-rótulos do valor conhecido: **88,3%** (leave-one-photo-out).",
                  "Cenas inéditas: **90,0%** [79,9–95,3] (54/60).",
                  "Nos modelos adaptados, **54 de 55** leituras *ok* corretas."]),

    dict(layout="table", title="Pacote do MATLAB (RB-5): 38 resistores pontuados", header=True, font=36,
         col_widths=[0.40, 0.20, 0.20, 0.20],
         rows=[["Modelo", "Exatos", "Entre as 3 melhores", "ok: corretos/total"],
               ["Sem adaptação ao MATLAB", RB5["zero_top1"], RB5["zero_top3"], RB5["zero_ok"]],
               ["Adaptado, 4 dobras por imagem", RB5["cv_top1"], RB5["cv_top3"], RB5["cv_ok"]]]),

    dict(layout="image", title="Exemplos de saída", image=FIG / "qualitativo.png",
         caption="**Figura 5**: saída do modelo entregue; (a) e (c) estão na adaptação, logo são ilustrativas. Verde = ok, laranja = revisar, vermelho = ilegível."),

    dict(layout="text", title="Leitura do resultado do MATLAB",
         bullets=["Sem adaptação: **15 de 38** exatos, mas **35 de 38** entre as três melhores.",
                  "Erros típicos: marrom escuro lido como preto, dourado como amarelo.",
                  "Adaptado por imagem: **38 de 38**, número **otimista**.",
                  "O pacote repete valores (220 Ω, 1 kΩ, 10 kΩ são 31 de 38) e as mesmas peças.",
                  "Contagem: 14 de 16 imagens exatas, 3 falsos positivos (LEDs e capacitor)."]),

    dict(layout="section", title="Conclusão"),

    dict(layout="text", title="Limitações",
         bullets=["**Vazamento** no teste do HiRes; só o RB-2 é livre dele (171 imagens, 22 grupos).",
                  "**Domínio:** sem adaptação a leitura cai e a confiança também falha.",
                  "**Distratores:** LEDs e capacitores geram falsos positivos; peças coladas se fundem.",
                  "**Escopo:** axiais de 3, 4 e 5 faixas; vídeo só testado com dados sintéticos.",
                  "**Rótulos:** os valores da fita e do MATLAB foram verificados pelo autor."]),

    dict(layout="text", title="Conclusão e trabalhos futuros",
         paragraphs=[
             "Um **único pipeline** detecta, conta e lê valor e tolerância, **abstendo-se** quando duvida: "
             "92,4% de leitura exata em valores inéditos e 40 de 40 cenas com contagem exata.",
             "A **decodificação probabilística** eleva a leitura com máscaras reais de 81,4% para 97,7%, "
             "e a **adaptação com poucas fotos** leva a fita de 4–6 para 53–54 acertos em 60.",
             "**Futuro:** negativos para o detector, separar caixas fundidas, vídeos reais, SMD e 6 faixas.",
         ]),

    dict(layout="references", title="Referências",
         refs=["AUTORES DO HIRES. HiRes: A Hierarchical Cascaded Method for Resistor Value Identification. "
               "arXiv:2606.30179, 2026.",
               "CAOILE, C. K. Automatic Resistor Value Detection Using Computer Vision and Machine Learning. "
               "*Journal of Engineering and Technology for Sustainability and Resilience*, v. 1, 2026.",
               "ZHOU, Z. et al. UNet++: A Nested U-Net Architecture for Medical Image Segmentation. *DLMIA*, 2018.",
               "TAN, M.; LE, Q. EfficientNet: Rethinking Model Scaling for CNNs. *ICML*, 2019.",
               "JOCHER, G.; QIU, J. Ultralytics YOLO26. https://github.com/ultralytics/ultralytics, 2026.",
               "IEC 60062:2016. Marking codes for resistors and capacitors.",
               "GUO, C. et al. On Calibration of Modern Neural Networks. *ICML*, 2017.",
               "ARAUJO, G. M. Processamento de dados visuais utilizando deep learning. Vídeo, 2026."]),

    dict(layout="thanks", title="OBRIGADO!"),
    dict(layout="logo"),
    dict(layout="blank"),
]
