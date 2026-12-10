"""Generate the final PS2 resistor benchmark report and slide PDF.

Figures use benchmark tables and authentic images from the cited datasets.
Run from the repository root with its Python environment.
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import cm, inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle, KeepTogether)


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "final"
REVIEW = ROOT / "outputs" / "benchmark_review"
PREP = ROOT / "work" / "dataset_benchmarks" / "preparation_summary.json"
BENCH = REVIEW / "benchmark_summary.json"
DETECTOR_CSV = REVIEW / "detector.csv"
BANDS_CSV = REVIEW / "faixas.csv"
CLASSIC_CSV = REVIEW / "classico_vs_yolo.csv"
HIRES_METRICS = REVIEW / "hires_reproduction_metrics.json"
FUSION_CSV = REVIEW / "hires_fusion_20261209.csv"
PHOTO_COVER = ROOT / "work" / "dataset_benchmarks" / "raw" / "bands_rit_v1" / "test" / "images" / "002_jpg.rf.09decfdcddc0b0da4a29ddba7f082921.jpg"
PHOTO_REPORT = ROOT / "work" / "dataset_benchmarks" / "raw" / "bands_jaymarks_v2" / "test" / "images" / "4B-100R-T5-2_jpg.rf.34dc1d3ff9eaa9fd75444fce8331dcdb.jpg"
PHOTO_HIRES = ROOT / "work" / "research_hires" / "datasets" / "test" / "4B-100R-T5-8_jpg.rf.rR0rwKcCmVPXlXFM1JNQ.jpg"

NAVY = colors.HexColor("#073B69")
BLUE = colors.HexColor("#0E5A92")
CYAN = colors.HexColor("#54C4D8")
INK = colors.HexColor("#16212B")
MUTED = colors.HexColor("#586B7C")
PALE = colors.HexColor("#EEF4F8")
GRID = colors.HexColor("#CCD7E0")
WHITE = colors.white

DATASETS = [
    ("Samu / Electronic Components v2", "detector", 417, "CC BY 4.0"),
    ("Resistor Ohm Classes v1", "detector", 62, "Public Domain"),
    ("YC Resistor v1", "detector", 197, "CC BY 4.0"),
    ("JB Resistor and Band v6", "detector+faixas", 131, "CC BY 4.0"),
    ("Jaymarks Resistor and Band v2", "faixas", 131, "CC BY 4.0"),
    ("RIT Color Band Detection5 v1", "faixas", 35, "Public Domain"),
    ("JB Band Detection YF2NS v1", "faixas", 20, "CC BY 4.0"),
    ("My Training Resistor Band v2", "faixas", 19, "CC BY 4.0"),
    ("ResistorProject Band Detection YZ v1", "faixas", 12, "CC BY 4.0"),
    ("Junção de faixas", "faixas", 348, "treino/teste por origem"),
    ("Junção de detectores", "detector", 807, "treino/teste por origem"),
]

DETECTOR_LINKS = {
    "Samu / Electronic Components v2": "https://universe.roboflow.com/samu-drioq/electronic-components-d6uul/dataset/2",
    "Resistor Ohm Classes v1": "https://universe.roboflow.com/resistor-8704k/resistor-qjwqu",
    "YC Resistor v1": "https://universe.roboflow.com/yc-cizso/resistor-ifx5j",
    "JB Resistor and Band v6": "https://universe.roboflow.com/jbhepner/resistor-and-band-detection/dataset/6",
    "Jaymarks Resistor and Band v2": "https://universe.roboflow.com/jaymarks-workspace/resistor-and-band-detection-cloe1/dataset/2",
    "RIT Color Band Detection5 v1": "https://universe.roboflow.com/rochester-institute-of-technology-dubai-6oda9/resistor-color-band-detection5",
    "JB Band Detection YF2NS v1": "https://universe.roboflow.com/jbhepner/resistor-band-detection-yf2ns",
    "My Training Resistor Band v2": "https://universe.roboflow.com/my-training-vnq4n/resistor-band-v4ryy/dataset/2",
    "ResistorProject Band Detection YZ v1": "https://universe.roboflow.com/resistorproject/resistor-band-detection-yz",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def setup_fonts() -> tuple[str, str, str, str]:
    fonts = Path(r"C:\Windows\Fonts")
    candidates = [("TimesNewRoman", "times.ttf"), ("TimesNewRoman-Bold", "timesbd.ttf"),
                  ("Arial", "arial.ttf"), ("Arial-Bold", "arialbd.ttf")]
    found = {}
    for name, filename in candidates:
        p = fonts / filename
        if p.exists():
            pdfmetrics.registerFont(TTFont(name, str(p)))
            found[name] = name
    serif = found.get("TimesNewRoman", "Times-Roman")
    serif_bold = found.get("TimesNewRoman-Bold", "Times-Bold")
    sans = found.get("Arial", "Helvetica")
    sans_bold = found.get("Arial-Bold", "Helvetica-Bold")
    return serif, serif_bold, sans, sans_bold


SERIF, SERIF_BOLD, SANS, SANS_BOLD = setup_fonts()


def make_charts() -> dict[str, Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)
    det = read_csv(DETECTOR_CSV)
    band = read_csv(BANDS_CSV)
    classic = read_csv(CLASSIC_CSV)
    outputs: dict[str, Path] = {}

    names = ["Samu", "Ohm", "YC", "JB v6", "Mesclado"]
    internal = [next(r for r in det if r["model"] == k and r["split"] == "internal")
                for k in ["resistor_main_samu_v2", "resistor_ohm_classes", "resistor_generic_yc", "resistor_and_bands_jb_v6", "merged"]]
    ext61 = [next(r for r in det if r["model"] == k and r["split"] == "external_electrocom61") for k in ["resistor_main_samu_v2", "resistor_ohm_classes", "resistor_generic_yc", "resistor_and_bands_jb_v6", "merged"]]
    exth = [next(r for r in det if r["model"] == k and r["split"] == "external_hires") for k in ["resistor_main_samu_v2", "resistor_ohm_classes", "resistor_generic_yc", "resistor_and_bands_jb_v6", "merged"]]
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    x = np.arange(len(names)); w = .24
    for i, (lab, rows, color) in enumerate([("Teste interno", internal, "#0E5A92"), ("ElectroCom61", ext61, "#E08B45"), ("HiRes detecção", exth, "#50A69A")]):
        ax.bar(x+(i-1)*w, [float(r["mAP50"]) for r in rows], w, label=lab, color=color)
    ax.set_xticks(x, names); ax.set_ylim(0, 1); ax.set_ylabel("mAP@0,50"); ax.grid(axis="y", alpha=.2); ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.set_title("Detecção de resistores: forte variação entre domínios", loc="left", weight="bold")
    fig.tight_layout(); outputs["detector"] = figdir / "detector_domain_comparison.png"; fig.savefig(outputs["detector"], dpi=200); plt.close(fig)

    bnames = ["Jaymarks", "RIT", "JB YF2NS", "Meu dataset", "ResistorProj", "JB v6", "Mesclado"]
    bvals = [float(r["mAP50"]) for r in band]
    ns = [int(r["images"]) for r in band]
    exact = [float(r["exact_value_tolerance"]) for r in band]
    strict = [float(r["strict_all_images"]) for r in band]
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    y = np.arange(len(bnames)); h=.25
    ax.barh(y+h, bvals, h, label="mAP@0,50 das faixas", color="#0E5A92")
    ax.barh(y, exact, h, label="Valor e tolerância exatos*", color="#54C4D8")
    ax.barh(y-h, strict, h, label="Acerto estrito por imagem", color="#E08B45")
    ax.set_yticks(y, [f"{n} (n={v})" for n,v in zip(bnames,ns)]); ax.invert_yaxis(); ax.set_xlim(0,1.05); ax.grid(axis="x",alpha=.2); ax.legend(frameon=False,fontsize=8,loc="lower right")
    ax.set_title("Detecção e leitura das faixas nos testes de cada dataset", loc="left", weight="bold")
    fig.tight_layout(); outputs["bands"] = figdir / "bands_comparison.png"; fig.savefig(outputs["bands"],dpi=200); plt.close(fig)

    classic_merged = next(r for r in classic if r["model"] == "merged")
    fig, ax = plt.subplots(figsize=(7.5,3.6))
    methods=["Visão clássica\n(HSV + morfologia)","YOLO26n\n(mesclado)"]
    vals=[float(classic_merged["mAP50_classic"]),float(classic_merged["mAP50"])]
    bars=ax.bar(methods,vals,color=["#E08B45","#0E5A92"],width=.52)
    ax.set_ylim(0,.95); ax.set_ylabel("mAP@0,50"); ax.grid(axis="y",alpha=.2)
    for bar,v in zip(bars,vals): ax.text(bar.get_x()+bar.get_width()/2,v+.025,f"{v:.3f}",ha="center",weight="bold")
    ax.set_title("Faixas no mesmo teste: visão clássica e YOLO",loc="left",weight="bold")
    fig.tight_layout(); outputs["classic"] = figdir / "classic_vs_yolo.png"; fig.savefig(outputs["classic"],dpi=200); plt.close(fig)

    end_labels=["HiRes oficial\n(reproduzido)","YOLO26n\nmesclado", "Fusão\nHiRes + YOLO26n", "CV clássica\nfull-frame"]
    end_values=[91/106,52/106,50/106,0.0]
    fig, ax=plt.subplots(figsize=(8.5,3.9))
    bars=ax.bar(end_labels,end_values,color=["#0E5A92","#54C4D8","#E08B45","#9AA7B2"],width=.6)
    ax.set_ylim(0,1); ax.set_ylabel("Imagens com valor e tolerância corretos"); ax.grid(axis="y",alpha=.2)
    for bar,v in zip(bars,end_values): ax.text(bar.get_x()+bar.get_width()/2,v+.025,f"{int(round(v*106))}/106 · {v*100:.1f}%",ha="center",weight="bold",fontsize=9)
    ax.set_title("Leitura ponta a ponta no conjunto externo HiRes",loc="left",weight="bold")
    fig.tight_layout(); outputs["e2e"] = figdir / "end_to_end_hires.png"; fig.savefig(outputs["e2e"],dpi=200); plt.close(fig)
    return outputs


def make_report(charts: dict[str, Path]) -> Path:
    out = OUT / "Relatorio_Processamento_de_Sinais_2_Resistores.pdf"
    page_w, page_h = A4
    doc = SimpleDocTemplate(str(out), pagesize=A4, rightMargin=2.2*cm, leftMargin=2.2*cm,
                            topMargin=2.1*cm, bottomMargin=1.9*cm, title="Contagem e identificação automática do valor de resistores em imagens",
                            author="Pedro Nicollas Pereira Azevedo Della Torre Bastos")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodyPT", parent=styles["BodyText"], fontName=SERIF, fontSize=10.4, leading=14.4, spaceAfter=7, alignment=4, textColor=INK))
    styles.add(ParagraphStyle(name="H1PT", parent=styles["Heading1"], fontName=SERIF_BOLD, fontSize=15, leading=18, spaceBefore=5, spaceAfter=7, textColor=INK, keepWithNext=True))
    styles.add(ParagraphStyle(name="H2PT", parent=styles["Heading2"], fontName=SERIF_BOLD, fontSize=11.3, leading=14, spaceBefore=4, spaceAfter=5, textColor=INK, keepWithNext=True))
    styles.add(ParagraphStyle(name="SmallPT", parent=styles["BodyText"], fontName=SERIF, fontSize=8.2, leading=10.5, spaceAfter=4, textColor=MUTED))
    styles.add(ParagraphStyle(name="CaptionPT", parent=styles["BodyText"], fontName=SERIF, fontSize=8.4, leading=10.5, alignment=TA_CENTER, spaceBefore=3, spaceAfter=7, textColor=MUTED))
    styles.add(ParagraphStyle(name="CoverInstitution", parent=styles["BodyText"], fontName=SERIF_BOLD, fontSize=10.5, leading=15, alignment=TA_CENTER, textColor=INK))
    styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], fontName=SERIF, fontSize=22, leading=29, alignment=TA_CENTER, textColor=INK))
    styles.add(ParagraphStyle(name="CoverAuthor", parent=styles["BodyText"], fontName=SERIF, fontSize=12, leading=16, alignment=TA_CENTER, textColor=INK))
    styles.add(ParagraphStyle(name="TableHead", parent=styles["BodyText"], fontName=SERIF_BOLD, fontSize=8.0, leading=9.2, textColor=WHITE, alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="TableCell", parent=styles["BodyText"], fontName=SERIF, fontSize=7.8, leading=9.5, textColor=INK))
    styles.add(ParagraphStyle(name="TableNum", parent=styles["BodyText"], fontName=SERIF, fontSize=7.8, leading=9.5, textColor=INK, alignment=TA_RIGHT))

    def p(t, style="BodyPT"):
        return Paragraph(t, styles[style])
    def tbl(data, widths, font=7.8):
        table=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),NAVY), ("TEXTCOLOR",(0,0),(-1,0),WHITE),
            ("GRID",(0,0),(-1,-1),.35,GRID), ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
            ("LEFTPADDING",(0,0),(-1,-1),5), ("RIGHTPADDING",(0,0),(-1,-1),5),
            ("TOPPADDING",(0,0),(-1,-1),4), ("BOTTOMPADDING",(0,0),(-1,-1),4),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE,PALE]),
        ])); return table

    det = read_csv(DETECTOR_CSV); band = read_csv(BANDS_CSV); classic = read_csv(CLASSIC_CSV)
    prep=json.loads(PREP.read_text(encoding="utf-8")); hires=json.loads(HIRES_METRICS.read_text(encoding="utf-8"))
    det_internal={r["model"]:r for r in det if r["split"]=="internal"}
    det_electro={r["model"]:r for r in det if r["split"]=="external_electrocom61"}
    det_hires={r["model"]:r for r in det if r["split"]=="external_hires"}
    story=[Spacer(1,1.6*cm),
        p("UFCIRJ<br/>ENGENHARIA ELETRÔNICA<br/>PROCESSAMENTO DE SINAIS 2<br/>Prof. Gabriel Matos Araujo","CoverInstitution"),
           Spacer(1,3.8*cm),
           p("CONTAGEM E IDENTIFICAÇÃO AUTOMÁTICA<br/>DO VALOR DE RESISTORES<br/>EM IMAGENS","CoverTitle"),
           Spacer(1,3.5*cm),
           p("Pedro Nicollas Pereira Azevedo Della Torre Bastos","CoverAuthor"),
           Spacer(1,3.0*cm),
           p("Rio de Janeiro, RJ<br/>Dezembro de 2026","CoverAuthor"),
           PageBreak()]

    story += [p("Resumo","H1PT"), p("O projeto foi dividido em duas tarefas: localizar e contar resistores axiais; depois, ler as faixas de cor e calcular valor e tolerância. Treinei modelos YOLO26n com conjuntos Roboflow separados e combinados. Também comparei a leitura das faixas com um método clássico de visão computacional e executei novamente o pipeline público HiRes.", "BodyPT"), p("No teste interno do conjunto Samu, a contagem exata foi de 98,3%. Em imagens de outras origens, o desempenho caiu. No teste ponta a ponta de 106 imagens HiRes, o modelo combinado acertou valor e tolerância em 52 imagens (49,1%); o HiRes reproduzido acertou 91 (85,8%). A fusão testada ficou em 50 (47,2%), e o método clássico não acertou nenhum valor nesse conjunto. Nos dados usados, detectar o componente foi mais simples que ler todas as faixas na ordem correta.", "BodyPT"), p("Palavras-chave: resistor; visão computacional; YOLO26; segmentação; código de cores; benchmark.","SmallPT"), p("1. Introdução e descrição do problema","H1PT"), p("Em um resistor axial, a ordem e a cor das faixas determinam os algarismos, o multiplicador e a tolerância. Reflexos, desfoque, sombras e rotação podem esconder uma faixa ou mudar a leitura. Por isso, localizar o componente é só a primeira parte do problema.", "BodyPT"), p("Avaliei a contagem separadamente da leitura das faixas e do resultado ponta a ponta. Assim, quando o valor final está errado, é possível verificar se o componente não foi detectado ou se a sequência de cores falhou.", "BodyPT"), PageBreak()]

    story += [p("2. Objetivos e metodologia","H1PT"), p("O objetivo foi comparar modelos treinados em datasets de resistores, avaliar o efeito de combinar os conjuntos, medir a transferência para imagens de outra origem e confrontar YOLO com uma referência clássica. O código do projeto mantém os experimentos em notebooks Jupyter; o treinamento foi executado na RTX 5060 do servidor remoto."), p("Pipeline avaliado","H2PT"), p("Para detecção e contagem, o YOLO26n produz caixas para a classe <i>resistor</i>. Para a leitura, o modelo detecta caixas por cor; os centros são projetados no eixo principal do componente, ordenados e convertidos pela tabela de código de cores. A estimativa de valor e tolerância é então comparada com o nome/etiqueta de cada imagem. O benchmark clássico usa limiares HSV, morfologia, componentes/contornos e o mesmo tipo de decodificação."), p("A referência HiRes usa detector YOLOv8n, segmentação semântica U-Net++ com encoder EfficientNet-B2 e decodificação geométrica com separação de faixas preservando lacunas e validação E24 [2]. O repositório e os pesos públicos foram executados como baseline; não foram retreinados. A tentativa de fusão usou o detector/segmentador HiRes e o detector YOLO26n de faixas mescladas, substituindo uma cor quando a maioria dos pixels segmentados dentro da caixa concordava com outra classe. O limiar foi fixado em 0,60 para essa execução."), p("Métricas","H2PT"), p("Detecção: mAP@0,50, precisão, recall e contagem exata por imagem. Identificação de faixas: mAP@0,50, sequência correta nas imagens decodificáveis e acerto estrito em todas as imagens. Ponta a ponta: proporção das 106 imagens com valor <b>e</b> tolerância exatamente iguais ao rótulo. A contagem exata inclui imagens sem resistor; por isso também se informa a taxa entre imagens positivas."), PageBreak()]

    story += [p("3. Datasets","H1PT"), p("Os conjuntos Roboflow foram tratados como fontes separadas antes da união. Os dados baixados não vieram da pasta de tentativa anterior do usuário. Classes e rótulos foram normalizados para uma classe de resistor no detector e 13 cores de faixa no detector de bandas."), p("As tabelas mostram o tamanho do teste próprio de cada fonte; os números não devem ser interpretados como uma comparação sob uma única amostra comum.")]
    rows=[[p("Conjunto de detecção","TableHead"),p("Imagens de teste","TableHead"),p("mAP@0,50","TableHead"),p("Contagem exata","TableHead")]]
    for name,short in [("resistor_main_samu_v2","Samu / Electronic Components v2"),("resistor_ohm_classes","Resistor Ohm Classes v1"),("resistor_generic_yc","YC Resistor v1"),("resistor_and_bands_jb_v6","JB Resistor and Band v6"),("merged","Conjunto mesclado")]:
        r=det_internal[name]
        rows.append([p(short,"TableCell"),p(r["images"],"TableNum"),p(f'{float(r["mAP50"]):.3f}',"TableNum"),p(f'{float(r["exact_count_rate"])*100:.1f}%',"TableNum")])
    story += [tbl(rows,[8.2*cm,2.8*cm,2.2*cm,2.7*cm]),Spacer(1,5),p("Conjuntos de teste para bandas","H2PT")]
    rows=[[p("Fonte","TableHead"),p("Imagens","TableHead"),p("mAP@0,50","TableHead"),p("Sequência exata*","TableHead"),p("Estrito","TableHead")]]
    for r in band:
        short={"bands_jaymarks_v2":"Jaymarks v2","bands_rit_v1":"RIT v1","bands_jb_yf2ns":"JB YF2NS","bands_my_training_v2":"My Training v2","bands_resistorproject_yz":"ResistorProject YZ","resistor_and_bands_jb_v6":"JB v6","merged":"Mesclado"}[r["model"]]
        rows.append([p(short,"TableCell"),p(r["images"],"TableNum"),p(f'{float(r["mAP50"]):.3f}',"TableNum"),p(f'{float(r["exact_sequence"])*100:.1f}% ',"TableNum"),p(f'{float(r["strict_all_images"])*100:.1f}% ',"TableNum")])
    story += [tbl(rows,[4.0*cm,1.8*cm,2.2*cm,3.4*cm,2.3*cm]),p("*Sequência exata calculada nas imagens decodificáveis. “Estrito” usa todas as imagens do teste e penaliza falha/abstenção. Os tamanhos variam de 12 a 348 imagens.","SmallPT"),p("O principal conjunto do detector foi Electronic Components v2 (Samu). A exportação preparada contém 9.842 imagens únicas: 8.593 treino, 832 validação e 417 teste; 2.792 imagens de treino/validação/teste têm resistor e há 3.945 caixas. A contagem diverge ligeiramente dos valores resumidos na proposta por exportação/remoção de duplicata exata. O dataset combinado de detecção contém 17.414 imagens de treino, 1.417 de validação e 807 de teste. Para o conjunto externo ElectroCom61, foram amostradas 100 imagens balanceadas (50 positivas e 50 sem resistor); o artigo do dataset descreve 2.121 imagens e 61 classes [5]."),p("A avaliação de valor usou as 106 imagens de teste disponibilizadas pelo projeto HiRes. As fotos são reais e os rótulos nominais e de tolerância foram extraídos dos nomes/etiquetas do dataset, não criados para o relatório.","BodyPT"),PageBreak()]

    story += [p("4. Protocolo de treinamento e avaliação","H1PT"), p("Foram treinados 12 modelos YOLO26n: cinco configurações de detecção (quatro fontes individuais e a união) e sete configurações de faixas (seis fontes individuais e a união). O orçamento foi fixado em 20 épocas e 640 pixels por imagem. O treino agregado terminou em aproximadamente 1 h 55 min na RTX 5060. O script não usou parada antecipada; todos os modelos receberam o limite fixo de épocas. Esta escolha torna a comparação reproduzível, mas não demonstra que 20 épocas seja ótimo para cada dataset."), p("A divisão de cada exportação em treino/validação/teste foi preservada. O conjunto mesclado foi formado após normalização das classes e auditoria de hashes exatos. Duplicatas quase idênticas, cenas repetidas e diferenças de política de anotação entre projetos podem ainda afetar a independência dos splits. O conjunto de bandas possui escalas pequenas e distribuição desigual entre classes; por isso, resultados em amostras de 12–35 imagens têm grande incerteza."), p("A mAP@0,50 mede localização/classificação de caixas com IoU ≥ 0,50. A taxa de contagem exata compara o total previsto e anotado em cada imagem. No teste externo de valor, “exato” significa igualdade do valor em ohms e da tolerância impressa; não significa erro analógico dentro de uma faixa de tolerância elétrica. A reprodução HiRes também é mostrada sob duas regras: qualquer detecção correta por imagem (comparável à taxa publicada) e somente a detecção principal."), p("Resumo da execução","H2PT"), p("GPU: NVIDIA RTX 5060, 8 GB. Modelo próprio: YOLO26n via Ultralytics; imgsz=640; 20 épocas fixas. HiRes: pesos públicos YOLOv8n e U-Net++/EfficientNet-B2; inferência em 106 imagens. Os 12 modelos são benchmarks, não um único modelo pronto para implantação."),PageBreak()]

    story += [p("5. Resultados de detecção e contagem","H1PT"), p("Nos testes internos, o detector Samu teve 0,920 mAP@0,50 e 98,3% de contagem exata em 417 imagens; dentro das 96 imagens positivas, 91 foram contadas corretamente (94,8%). O modelo Resistor Ohm Classes alcançou 0,980 mAP e 100% de contagem, mas seu teste tinha apenas 62 imagens positivas e nenhuma negativa. YC teve 0,936 mAP em 197 imagens. A união marcou 0,833 mAP e 89,6% de contagem exata em 807 imagens, abaixo do Samu no próprio domínio, mas em uma amostra mais ampla."), Image(str(charts["detector"]),width=16.0*cm,height=6.4*cm), p("Figura 1. mAP@0,50 em testes internos e externos de detecção. As fontes externas não são intercambiáveis; o gráfico mostra a mudança de domínio.","CaptionPT"), p("No conjunto externo de detecção HiRes (180 imagens, 273 resistores), YC foi o melhor dos detectores próprios (mAP@0,50=0,547; contagem exata=73,9%). A união obteve 0,280 mAP e 71,7% de contagem exata. No sample ElectroCom61, os mAP foram próximos de zero (0–0,010) e o recall foi nulo ou quase nulo. A contagem isolada nesse sample variou entre 15% e 50%; logo, as boas taxas internas não sustentam robustez em imagens de outra origem."), PageBreak()]

    story += [p("6. Identificação das faixas","H1PT"), p("A melhor mAP@0,50 entre os testes de banda com amostra maior foi JB v6: 0,839 em 131 imagens. A união ficou em 0,820 em 348 imagens e obteve sequência correta em 55,4% das imagens decodificáveis; o acerto estrito caiu a 38,8% quando abstenções/falhas entram no denominador. My Training registrou 1,000 mAP e 100% de sequência correta, mas em apenas 19 imagens, com 42,1% de acerto estrito: resultado insuficiente para escolher esse modelo como vencedor."), Image(str(charts["bands"]),width=16.0*cm,height=7.0*cm), p("Figura 2. Detecção de faixas e leitura no teste próprio de cada fonte. “Estrito” inclui todas as imagens; as amostras têm tamanhos distintos.","CaptionPT"), p("No benchmark ponta a ponta das 106 imagens HiRes, usando detector de resistor mesclado e variando o detector de faixas, JB YF2NS foi a melhor fonte individual: 29/106 (27,4%) leituras exatas. A banda mesclada com o detector mesclado atingiu 52/106 (49,1%). Esse resultado é um teste de domínio externo, não uma validação equivalente aos pequenos testes internos."), p("A principal dificuldade permanece a sequência completa: uma única faixa omitida, invertida ou classificada de modo incorreto altera o valor. A detecção de caixas por cor não entrega por si só máscaras precisas nem distingue com segurança duas faixas próximas da mesma cor.","BodyPT"),PageBreak()]

    story += [p("7. Métodos clássicos e modelos aprendidos","H1PT"), p("A referência clássica usa segmentação HSV, operações morfológicas, contornos/componentes conectados e uma tabela do código IEC 60062 [6]. Na união de 348 imagens, a mAP@0,50 clássica foi 0,087 contra 0,820 do YOLO26n, uma diferença de 0,733 pontos (o YOLO teve 9,4 vezes a mAP). O F1 clássico foi 0,050; o detector neural da união alcançou precisão 0,856 e recall 0,815, correspondendo a F1≈0,835."), Image(str(charts["classic"]),width=13.5*cm,height=6.4*cm), p("Figura 3. mAP@0,50 no mesmo teste da união de datasets de faixas (348 imagens).", "CaptionPT"), p("No teste full-frame de valor HiRes, a referência clássica encontrou algum resistor em 38,7% das imagens, mas não acertou valor e tolerância em nenhuma (0/106). A taxa zero é específica desta implementação e deste conjunto, não uma afirmação de que todo método clássico falha. A comparação de mAP é de caixas de faixa, e não substitui a avaliação ponta a ponta."), PageBreak()]

    story += [p("8. Reprodução do HiRes e tentativa de fusão","H1PT"), p("O pipeline público HiRes foi executado com os pesos fornecidos pelos autores em uma RTX 5060. O resultado correspondeu ao publicado: 106 imagens, 117 resistores detectados, 98 valores decodificados e 91 imagens com valor e tolerância exatos quando se considera qualquer detecção retornada (85,8%). Considerando somente a detecção principal, foram 89/106 (84,0%). A saída `results.txt` reproduzida foi byte a byte idêntica ao arquivo existente, com SHA-256 registrado nos artefatos de benchmark. O artigo relata 85,8% (91/106), com intervalo de confiança de 95% de 78,0% a 91,9% [2]."), Image(str(charts["e2e"]),width=15.8*cm,height=7.0*cm), p("Figura 4. Valor e tolerância exatos no conjunto de 106 imagens. O resultado HiRes é uma reprodução dos pesos/código públicos, não um treino próprio.","CaptionPT"), p("A fusão experimental manteve o detector e o segmentador HiRes e usou YOLO26n mesclado para propor caixas de banda. A cor da caixa era substituída quando a maioria dos pixels segmentados indicava outra cor, com limiar fixo de 0,60. O resultado foi 50/106 (47,2%) para valor e tolerância exatos; o detector de banda sozinho, com o mesmo decoder, marcou 49/106 (46,2%). A fusão ganhou um caso sobre o detector sozinho, mas ficou 41 casos abaixo da reprodução HiRes. Não é uma melhoria do HiRes e não foi adotada como melhor modelo."), PageBreak()]

    story += [p("9. Inspeção qualitativa e limitações","H1PT"), Image(str(PHOTO_REPORT),width=8.0*cm,height=8.0*cm), p("Figura 5. Foto original do teste Jaymarks v2; as caixas anotam, da esquerda para a direita, brown–black–brown–gold, equivalente a 100 Ω ±5%. Imagem sem alteração; fonte CC BY 4.0 [12].", "CaptionPT"), p("Limitações principais","H2PT"), p("• Os resultados de datasets individuais usam testes próprios e tamanhos muito diferentes; mAP de 1,000 com 19 imagens não é evidência de superioridade geral.<br/>• As exportações diferem em cena, recorte, classes e política de anotação. A união reduz o desempenho interno relativo do melhor dataset e não elimina a queda externa.<br/>• A regra de 20 épocas foi fixa; o benchmark não usou parada antecipada nem comparou sistematicamente diferentes durações.<br/>• Os dados disponíveis de faixas contêm caixas, não máscaras de pixel. A fusão usa segmentação HiRes pré-treinada e não retreina a segmentação com máscaras locais.<br/>• O teste de valor de 106 imagens foi consultado na reprodução e na exploração da fusão. Como a fusão foi executada com limiar previamente fixado e não escolhida por varredura do teste, os números descrevem essa tentativa; futuras variantes precisam de outro conjunto externo intocado.<br/>• O dataset ElectroCom61 tem 61 classes e variedade de cenários; a amostra de 100 imagens é útil como desafio, mas pequena para estimar desempenho de produção."), PageBreak()]

    story += [p("10. Conclusão","H1PT"), p("No teste próprio do Samu, a contagem exata chegou a 98,3%. Esse número não se manteve em imagens de outras fontes: no conjunto externo HiRes, o detector combinado obteve mAP@0,50 de 0,280. A amostra de 100 imagens do ElectroCom61 também foi difícil para os modelos treinados nos dados Roboflow.", "BodyPT"), p("Ler as faixas foi a etapa mais difícil. JB v6 teve a maior mAP entre os testes internos com amostra maior (0,839; 131 imagens). No teste completo de valor, porém, o modelo YOLO26n combinado acertou 52 de 106 imagens (49,1%).", "BodyPT"), p("A execução do HiRes com os pesos públicos reproduziu 91 acertos em 106 imagens (85,8%). A fusão com as caixas de faixas do YOLO26n chegou a 50 acertos. Portanto, essa fusão não melhorou o HiRes. O baseline clássico também ficou abaixo: marcou 0,087 mAP no teste de faixas e não leu corretamente nenhum valor nas 106 imagens.", "BodyPT"), p("Com os dados testados, a contagem já funciona em imagens parecidas com as de treino; a identificação completa do valor ainda não está pronta para fotos de qualquer origem. Para avançar, será necessário treinar com máscaras de faixa revisadas e reservar novas imagens externas para a avaliação final.", "BodyPT"), p("Em uma aplicação, a leitura deve vir acompanhada de uma medida de confiança. Se houver faixa faltando, ordem duvidosa ou baixa confiança, o sistema deve se abster e pedir conferência manual.", "BodyPT"), PageBreak()]

    refs = [
        '[1] Caoile, C. K. <i>Automatic Resistor Value Detection Using Computer Vision and Machine Learning</i>. JETSUR, 1(1), 10–16, 2026. DOI: <link href="https://doi.org/10.5281/zenodo.20699559" color="#0E5A92">10.5281/zenodo.20699559</link>.',
        '[2] AlHamidi, R. Y. et al. <i>HiRes: A Hierarchical Cascaded Method for Resistor Value Identification</i>. arXiv:2606.30179, 2026. <link href="https://arxiv.org/abs/2606.30179" color="#0E5A92">arxiv.org/abs/2606.30179</link>.',
        '[3] HiRes491. Repositório público HiRes. <link href="https://github.com/HiRes491/HiRes" color="#0E5A92">github.com/HiRes491/HiRes</link>. Acesso em 9 dez. 2026.',
        '[4] Ultralytics. <i>YOLO26</i>, documentação oficial. <link href="https://docs.ultralytics.com/models/yolo26/" color="#0E5A92">docs.ultralytics.com/models/yolo26</link>.',
        '[5] Sayeedi, M. F. A. et al. <i>ElectroCom61: A multiclass dataset for detection of electronic components</i>. Data in Brief, 59, 111331, 2025. <link href="https://pmc.ncbi.nlm.nih.gov/articles/PMC11847280/" color="#0E5A92">PMC11847280</link>.',
        '[6] IEC. <i>IEC 60062:2016 — Marking codes for resistors and capacitors</i>. <link href="https://webstore.iec.ch/en/publication/25395" color="#0E5A92">IEC Webstore</link>.',
        '[7] Roboflow Universe. <i>Electronic Components v2</i> (Samu). <link href="https://universe.roboflow.com/samu-drioq/electronic-components-d6uul/dataset/2" color="#0E5A92">dataset v2</link>.',
        '[8] Roboflow Universe. <i>Resistor Ohm Classes</i>. <link href="https://universe.roboflow.com/resistor-8704k/resistor-qjwqu" color="#0E5A92">dataset</link>.',
        '[9] Roboflow Universe. <i>Resistor</i> (YC). <link href="https://universe.roboflow.com/yc-cizso/resistor-ifx5j" color="#0E5A92">dataset</link>.',
        '[10] Roboflow Universe. <i>Resistor and Band Detection v6</i> (JB). <link href="https://universe.roboflow.com/jbhepner/resistor-and-band-detection/dataset/6" color="#0E5A92">dataset v6</link>.',
        '[11] Roboflow Universe. <i>Resistor Color Band Detection5</i> (RIT). <link href="https://universe.roboflow.com/rochester-institute-of-technology-dubai-6oda9/resistor-color-band-detection5" color="#0E5A92">dataset</link>.',
        '[12] Roboflow Universe. <i>Resistor and Band Detection v2</i> (Jaymarks). <link href="https://universe.roboflow.com/jaymarks-workspace/resistor-and-band-detection-cloe1/dataset/2" color="#0E5A92">dataset v2</link>.',
        '[13] Roboflow Universe. <i>Resistor Band Detection YF2NS</i> (JB). <link href="https://universe.roboflow.com/jbhepner/resistor-band-detection-yf2ns" color="#0E5A92">dataset</link>.',
        '[14] Roboflow Universe. <i>Resistor Band v2</i> (My Training). <link href="https://universe.roboflow.com/my-training-vnq4n/resistor-band-v4ryy/dataset/2" color="#0E5A92">dataset v2</link>.',
        '[15] Roboflow Universe. <i>Resistor Band Detection YZ</i> (ResistorProject). <link href="https://universe.roboflow.com/resistorproject/resistor-band-detection-yz" color="#0E5A92">dataset</link>.',
    ]
    story += [p("Referências","H1PT"), *[p(x,"SmallPT") for x in refs]]

    def cover(c, d):
        c.saveState(); c.setFillColor(WHITE); c.rect(0,0,page_w,page_h,fill=1,stroke=0)
        y=page_h-3.0*cm
        c.setFont(SERIF_BOLD,10.5)
        for line in ["UFCIRJ","ENGENHARIA ELETRÔNICA","PROCESSAMENTO DE SINAIS 2","Prof. Gabriel Matos Araujo"]:
            c.drawCentredString(page_w/2,y,line); y-=16
        c.setFont(SERIF,21)
        c.drawCentredString(page_w/2,page_h/2+18,"CONTAGEM E IDENTIFICAÇÃO AUTOMÁTICA")
        c.drawCentredString(page_w/2,page_h/2-12,"DO VALOR DE RESISTORES")
        c.drawCentredString(page_w/2,page_h/2-42,"EM IMAGENS")
        c.setFont(SERIF,12); c.drawCentredString(page_w/2,7.0*cm,"Pedro Nicollas Pereira Azevedo Della Torre Bastos")
        c.setFont(SERIF,10.5); c.drawCentredString(page_w/2,2.1*cm,"Rio de Janeiro, Rio de Janeiro, Brasil")
        c.drawCentredString(page_w/2,1.55*cm,"Dezembro de 2026")
        c.restoreState()

    def page(c, d):
        c.saveState(); c.setStrokeColor(INK); c.setLineWidth(.45); c.line(2.2*cm,page_h-1.25*cm,page_w-2.2*cm,page_h-1.25*cm)
        c.setFont(SERIF,8.5); c.setFillColor(MUTED); c.drawString(2.2*cm,page_h-1.0*cm,"Relatório — Processamento de Sinais 2")
        c.drawRightString(page_w-2.2*cm,page_h-1.0*cm,"Detecção e leitura de resistores")
        c.setFont(SERIF,9); c.drawCentredString(page_w/2,.9*cm,str(c.getPageNumber()-1)); c.restoreState()
    doc.build(story,onLaterPages=page)
    return out


def slide_text(c: canvas.Canvas, text: str, x: float, y_top: float, width: float,
               size: float=17, color=INK, bold=False, leading: float | None=None,
               align=TA_LEFT) -> float:
    st=ParagraphStyle("sl",fontName=SANS_BOLD if bold else SANS,fontSize=size,leading=leading or size*1.32,textColor=color,alignment=align)
    para=Paragraph(text,st); _,h=para.wrap(width,400); para.drawOn(c,x,y_top-h); return h


def make_presentation(charts: dict[str, Path]) -> Path:
    out=OUT/"Apresentacao_Processamento_de_Sinais_2_Resistores.pdf"
    w,h=960,540
    c=canvas.Canvas(str(out),pagesize=(w,h),pageCompression=1)
    # Prepare authentic photo crops and a restrained blue overlay for the cover.
    def draw_img(path: Path,x,y,width,height,cover=False):
        if not path.exists(): return
        im=PILImage.open(path).convert("RGB")
        iw,ih=im.size; scale=max(width/iw,height/ih) if cover else min(width/iw,height/ih)
        nw,nh=int(iw*scale),int(ih*scale); im=im.resize((nw,nh),PILImage.Resampling.LANCZOS)
        if cover:
            overlay=PILImage.new("RGB",im.size,(5,52,95)); im=PILImage.blend(im,overlay,.56)
        left=max(0,(nw-width)//2); top=max(0,(nh-height)//2)
        im=im.crop((left,top,left+int(width),top+int(height)))
        c.drawImage(ImageReader(im),x,y,width,height,mask="auto")
    def brand_mark(color):
        c.saveState(); c.setStrokeColor(color); c.setLineWidth(1.4)
        c.rect(w-101,28,68,47,stroke=1,fill=0)
        c.setFillColor(color); c.setFont(SANS_BOLD,15)
        c.drawCentredString(w-67,54,"UFCI"); c.drawCentredString(w-67,36,"RJ")
        c.restoreState()
    def chrome(title: str, idx: int, dark: bool=False, section: str=""):
        # Reference design: navy frame, inset panel, centered title and rule.
        bg=NAVY if dark else WHITE; fg=WHITE if dark else NAVY
        c.setFillColor(NAVY); c.rect(0,0,w,h,fill=1,stroke=0)
        c.setFillColor(bg); c.roundRect(18,18,w-36,h-36,9,fill=1,stroke=0)
        c.setFont(SANS_BOLD,32); c.setFillColor(fg); c.drawCentredString(w/2,h-73,title)
        c.setStrokeColor(CYAN if dark else NAVY); c.setLineWidth(2.0); c.line(70,h-123,w-70,h-123)
        c.setFont(SANS_BOLD,17); c.setFillColor(fg); c.drawString(34,28,f"{idx}")
        brand_mark(fg)
    def para(text,x,y,width,size=17,color=INK,bold=False,leading=None,align=TA_LEFT):
        return slide_text(c,text,x,y,width,size,color,bold,leading,align)
    def bullets(items,x,y,width,size=16,color=INK,spacing=14):
        cy=y
        for item in items:
            c.setFillColor(CYAN if color==WHITE else BLUE); c.circle(x+4,cy-9,3,fill=1,stroke=0)
            used=para(item,x+20,cy,width-20,size,color,False,size*1.32); cy-=used+spacing
        return cy
    def chart(path,x,y,width,height):
        c.drawImage(str(path),x,y,width,height,mask="auto",preserveAspectRatio=True,anchor="c")

    # 1. Cover: real resistor photo, tinted in the reference deck's blue treatment.
    draw_img(PHOTO_COVER,0,0,w,h,cover=True); c.setFillColor(colors.Color(.25,.46,.68,alpha=.44)); c.rect(0,0,w,h,fill=1,stroke=0)
    c.setFillColor(WHITE); c.setFont(SANS_BOLD,36)
    c.drawCentredString(w/2,h-165,"DETECÇÃO E LEITURA DE RESISTORES")
    c.drawCentredString(w/2,h-210,"EM IMAGENS")
    c.setStrokeColor(WHITE); c.setLineWidth(3); c.line(90,h-230,w-90,h-230)
    c.setFont(SANS_BOLD,16); c.drawCentredString(w/2,152,"Pedro Nicollas Pereira Azevedo Della Torre Bastos")
    c.setFont(SANS,12); c.drawCentredString(w/2,124,"Engenharia Eletrônica · Processamento de Sinais 2 · Prof. Gabriel Matos Araujo")
    c.drawCentredString(w/2,52,"UFCIRJ · Rio de Janeiro · Dezembro de 2026")
    c.setFont(SANS_BOLD,17); c.drawString(34,28,"1"); brand_mark(WHITE); c.showPage()

    # 2. Agenda, intentionally similar to the reference's dark-blue contents page.
    chrome("Sumário",2,True)
    para("1. Benchmark de contagem e localização",68,402,365,17,WHITE,True)
    bullets(["Datasets individuais e mesclado","Testes internos e externos"],82,370,360,14,WHITE,10)
    para("2. Leitura das faixas",510,402,360,17,WHITE,True)
    bullets(["Comparação entre fontes","YOLO versus visão clássica","Reprodução e fusão HiRes"],524,370,360,14,WHITE,10)
    c.showPage()

    # 3. Problem and output.
    chrome("O problema tem duas etapas: contar e identificar",3,False,"Problema")
    draw_img(PHOTO_REPORT,54,115,360,275,cover=True)
    para("Entrada: foto com resistores",454,375,440,19,NAVY,True)
    bullets(["Detectar e contar componentes","Localizar as faixas no corpo","Ordenar e converter cores em Ω e tolerância","Abster-se quando a leitura estiver ambígua"],454,335,435,16,INK,13)
    para("Anotação do exemplo: brown–black–brown–gold → 100 Ω ±5%.",454,132,430,13,MUTED,False)
    c.setFont(SANS,8); c.setFillColor(MUTED); c.drawString(54,82,"Foto original: Jaymarks v2, teste, CC BY 4.0 [12]"); c.showPage()

    # 4. Method diagram.
    chrome("Pipeline e tarefas avaliadas",4,True,"Metodologia")
    labels=[("01","Imagem"),("02","Detector de\nresistor"),("03","Recorte e\nalinhamento"),("04","Detector/segmentador\nde faixas"),("05","Ordem, código\ne valor")]
    x0=42; gap=16; bw=164; by=272; bh=112
    for i,(num,label) in enumerate(labels):
        x=x0+i*(bw+gap); c.setFillColor(colors.HexColor("#0E5A92") if i%2==0 else colors.HexColor("#14517D")); c.roundRect(x,by,bw,bh,8,fill=1,stroke=0)
        c.setFillColor(CYAN); c.setFont(SANS_BOLD,13); c.drawCentredString(x+bw/2,by+bh-25,num)
        c.setFillColor(WHITE); c.setFont(SANS_BOLD,14)
        for j,line in enumerate(label.split("\n")): c.drawCentredString(x+bw/2,by+51-j*19,line)
        if i<4:
            c.setStrokeColor(WHITE); c.setLineWidth(2); c.line(x+bw+2,by+bh/2,x+bw+gap-4,by+bh/2); c.line(x+bw+gap-9,by+bh/2-5,x+bw+gap-4,by+bh/2); c.line(x+bw+gap-9,by+bh/2+5,x+bw+gap-4,by+bh/2)
    para("Tarefa A: localização e contagem. Tarefa B: classe e ordem das faixas. Tarefa C: valor e tolerância corretos no pipeline completo.",70,215,820,18,WHITE,False,25,TA_CENTER)
    para("HiRes adiciona segmentação semântica, projeção geométrica, separação de faixas por lacunas e validação E24 [2].",95,132,770,14,CYAN,False,20,TA_CENTER); c.showPage()

    # 5. Data.
    chrome("Datasets e amostras de teste",5,False,"Dados")
    draw_img(PHOTO_HIRES,56,113,300,300,cover=True)
    para("Conjuntos próprios",395,386,490,18,NAVY,True)
    bullets(["Detecção: Samu 417 · Ohm 62 · YC 197 · JB v6 131","Faixas: 6 fontes individuais; teste mesclado com 348 imagens","Conjunto de detecção mesclado: 807 imagens de teste"],395,347,490,15,INK,10)
    para("Desafio externo",395,207,490,18,NAVY,True)
    bullets(["ElectroCom61: amostra de 100 imagens, 50 positivas e 50 vazias","HiRes: 180 imagens para detecção e 106 para leitura de valor"],395,172,490,14,INK,9)
    para("Foto real: benchmark externo HiRes [2]. ElectroCom61: Sayeedi et al., Data in Brief (2025) [5].",395,87,490,9,MUTED); c.showPage()

    # 6. Protocol.
    chrome("Treino e avaliação",6,True,"Protocolo")
    para("12 modelos YOLO26n",74,397,350,25,WHITE,True)
    bullets(["5 configurações de detecção","7 configurações para cores de faixa","20 épocas fixas · 640 px","Treinamento agregado: ~1 h 55 min","NVIDIA RTX 5060"],78,351,365,16,WHITE,10)
    para("Métricas",520,397,340,25,WHITE,True)
    bullets(["mAP@0,50 para caixas","Contagem exata por imagem","Sequência de bandas correta","Valor e tolerância exatamente iguais"],524,351,350,16,WHITE,13)
    para("Não foi usado early stopping. Os testes de cada dataset têm tamanhos e distribuições diferentes; os externos medem mudança de domínio.",93,120,780,14,CYAN,False,20,TA_CENTER); c.showPage()

    # 7. Detector internal.
    chrome("Contagem: 98,3% no teste do Samu",7,False,"Detecção")
    chart(charts["detector"],62,100,830,290)
    para("Samu: 0,920 mAP@0,50 e 98,3% de contagem exata (417 imagens). Entre as 96 imagens positivas, 91 tiveram a contagem correta (94,8%). A união teve 0,833 mAP e 89,6% de contagem exata em 807 imagens.",110,86,740,13,INK,False,18,TA_CENTER); c.showPage()

    # 8. Generalization.
    chrome("Em imagens externas, a detecção cai",8,True,"Generalização")
    para("No conjunto externo HiRes para detecção (180 imagens), o melhor detector próprio foi YC: mAP 0,547 e contagem exata 73,9%.",70,396,820,18,WHITE,False,24,TA_CENTER)
    para("Na amostra ElectroCom61 (100 imagens), mAP ficou entre 0 e 0,010. As contagens exatas variaram de 15% a 50%; a amostra tem 50 imagens positivas e 50 vazias.",78,294,800,18,WHITE,False,24,TA_CENTER)
    c.setFillColor(colors.HexColor("#14517D")); c.roundRect(230,110,500,90,10,fill=1,stroke=0)
    para("Conclusão: métricas internas não estimam bem a transferência para fotos de outra origem.",254,173,450,20,WHITE,True,26,TA_CENTER)
    para("ElectroCom61: Sayeedi et al. (2025) [5]. Métricas: benchmark local, 100 imagens amostradas.",42,39,800,8,CYAN); c.showPage()

    # 9. Band detection.
    chrome("JB v6 lidera a mAP em teste maior",9,True,"Leitura de faixas")
    chart(charts["bands"],48,112,864,290)
    para("JB v6 teve a maior mAP entre os testes com amostras maiores: 0,839 em 131 imagens. No conjunto mesclado, a mAP foi 0,820 em 348 imagens. A sequência saiu correta em 55,4% das imagens decodificáveis e em 38,8% do teste inteiro. My Training marcou 1,000 mAP, mas tinha só 19 imagens.",110,90,740,13,WHITE,False,18,TA_CENTER); c.showPage()

    # 10. Classical.
    chrome("YOLO supera o baseline clássico de faixas",10,False,"Visão clássica")
    chart(charts["classic"],105,120,750,270)
    para("No mesmo teste mesclado: HSV + morfologia + contornos = 0,087 mAP; YOLO26n = 0,820. Diferença: 0,733 ponto; 9,4× de razão entre mAP.",95,131,780,17,NAVY,True,24,TA_CENTER)
    para("No teste HiRes, a visão clássica detectou um resistor em 38,7% das imagens, mas não acertou valor e tolerância em nenhuma das 106. O resultado vale para esta implementação e amostra.",130,88,700,12,INK,False,17,TA_CENTER); c.showPage()

    # 11. HiRes.
    chrome("HiRes foi reproduzido: 91 de 106",11,True,"Baseline publicado")
    para("91/106",94,365,345,58,WHITE,True,65,TA_CENTER)
    para("85,8% com valor e tolerância exatos\nregra: qualquer detecção correta por imagem",100,290,330,16,CYAN,False,22,TA_CENTER)
    para("117 resistores detectados · 98 valores decodificados\n89/106 (84,0%) considerando somente a detecção principal",490,345,360,17,WHITE,False,24,TA_CENTER)
    para("Execução oficial com pesos públicos na RTX 5060. Saída reproduzida byte a byte. O paper reporta 85,8% e IC95% 78,0–91,9% [2].",98,170,764,14,WHITE,False,22,TA_CENTER)
    para("YOLOv8n + U-Net++/EfficientNet-B2 + projeção, lacunas e validação E24.",120,99,720,15,CYAN,True,20,TA_CENTER); c.showPage()

    # 12. Hybrid.
    chrome("A fusão testada não superou o HiRes",12,False,"Experimento")
    chart(charts["e2e"],76,115,808,270)
    para("Fusão: detector de resistor e segmentador HiRes + caixas de faixa do YOLO26n mesclado; correção de cor quando a maioria dos pixels na caixa concorda. Resultado: 50/106 (47,2%), um caso acima do detector de faixa sozinho, e abaixo do HiRes oficial.",76,132,808,13,INK,False,18,TA_CENTER)
    para("O limiar 0,60 foi definido antes da execução. Como o conjunto HiRes já foi usado nesta comparação, novas variantes precisam de outro teste externo.",42,88,780,8,MUTED); c.showPage()

    # 13. Limitations.
    chrome("O que ainda limita a leitura",13,True,"Limitações")
    bullets(["As exportações Roboflow anotam caixas de cor, não máscaras de pixels.","As divisões próprias variam de 12 a 348 imagens e têm políticas de anotação diferentes.","20 épocas fixas; não há parada antecipada nem comparação de orçamento por modelo.","A fusão experimental usa segmentador treinado em outro domínio.","O teste HiRes foi consultado; futuras variantes precisam de novo conjunto externo.","A saída final deve permitir abstenção e revisão humana quando houver ambiguidade."],82,405,800,17,WHITE,13)
    c.showPage()

    # 14. Conclusion and sources.
    chrome("Conclusão",14,False,"Resultado")
    para("No teste próprio do Samu, a contagem exata foi 98,3%. Em imagens externas, o desempenho caiu. Na leitura completa, o YOLO26n combinado acertou 52/106 imagens; o HiRes reproduzido, 91/106. A fusão testada chegou a 50/106 e não superou o HiRes.",75,397,810,18,NAVY,True,31,TA_CENTER)
    para("A leitura do valor ainda precisa melhorar antes de funcionar com fotos de diferentes origens.",100,202,760,16,INK,False,22,TA_CENTER)
    para("Referências: HiRes arXiv:2606.30179; repositório github.com/HiRes491/HiRes; Ultralytics YOLO26 docs; IEC 60062; ElectroCom61 (Data in Brief, 2025); Roboflow datasets citados no relatório.",95,96,770,10,MUTED,False,14,TA_CENTER)
    c.showPage(); c.save(); return out


def main() -> None:
    required=[BENCH,PREP,DETECTOR_CSV,BANDS_CSV,CLASSIC_CSV,HIRES_METRICS,FUSION_CSV,PHOTO_COVER,PHOTO_REPORT]
    missing=[str(p) for p in required if not p.exists()]
    if missing: raise FileNotFoundError("Required report source artifacts missing:\n"+"\n".join(missing))
    charts=make_charts()
    report=make_report(charts)
    presentation=make_presentation(charts)
    print(json.dumps({"report":str(report),"presentation":str(presentation),"charts":{k:str(v) for k,v in charts.items()}},ensure_ascii=False,indent=2))


if __name__=="__main__": main()
