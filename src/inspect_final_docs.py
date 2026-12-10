"""Render final PDFs for visual review and print compact page diagnostics."""
from pathlib import Path
import fitz
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "final"
FILES = ["Relatorio_Processamento_de_Sinais_2_Resistores.pdf",
         "Apresentacao_Processamento_de_Sinais_2_Resistores.pdf"]

for filename in FILES:
    pdf = OUT / filename
    doc = fitz.open(pdf)
    render_dir = OUT / "render" / pdf.stem
    render_dir.mkdir(parents=True, exist_ok=True)
    width = 1000 if filename.startswith("Relatorio") else 960
    paths = []
    print(f"\n{filename}: pages={len(doc)}, bytes={pdf.stat().st_size}, size={doc[0].rect.width:.1f}x{doc[0].rect.height:.1f} pt")
    for i, page in enumerate(doc, start=1):
        scale = width / page.rect.width
        page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).save(render_dir / f"page_{i:02d}.png")
        path = render_dir / f"page_{i:02d}.png"
        paths.append(path)
        content = " ".join(page.get_text().split())
        print(f"{i:02d}: chars={len(content)} :: {content[:125]}")
    cols = 3 if filename.startswith("Relatorio") else 4
    thumbs = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        image.thumbnail((420, 297), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (440, 325), "#dddddd")
        tile.paste(image, ((440-image.width)//2, 6))
        ImageDraw.Draw(tile).text((12, 306), path.stem, fill="#222222")
        thumbs.append(tile)
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols*440, rows*325), "#aaaaaa")
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % cols)*440, (i // cols)*325))
    contact = render_dir / "contact_sheet.png"
    sheet.save(contact)
    print("contact_sheet:", contact)
