#!/usr/bin/env python
"""
make_slides.py - programmatic renderer for the UFCIRJ "PWM / Rashid cap. 6" slide style.

The deck is laid out in a 2000x1125 px coordinate space (16:9, same numbers that were
measured on the reference PDF) as HTML/CSS and printed by headless Chromium to a
1440x810 pt PDF (the page size of the original).  Text is auto-fitted so that it never
overflows its box; images are scaled (contain) preserving aspect ratio and never cover
the logo.

Library use
-----------
    from make_slides import build
    build([
        {"layout": "title", "title": "Meu titulo", "names": ["Fulano"], "bg_image": "foto.jpg"},
        {"layout": "text", "title": "Introducao", "paragraphs": ["Texto com **negrito**."]},
        {"layout": "thanks"},
    ], "saida.pdf")

CLI
---
    python make_slides.py example_spec.py out.pdf [--png DIR] [--html]
    (the spec file defines SPEC = [...] or a function build_spec(); .json also accepted)

Run it with the venv interpreter:  .venv/bin/python make_slides.py ...

Inline markup in every text field:  **bold**   *italic*   ^{sup}   _{sub}   \\n = line break
Layouts and their fields are documented in LAYOUTS (bottom of file) / `python make_slides.py --layouts`.
"""
from __future__ import annotations

import argparse
import html
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
FONTS = HERE / "fonts"

BLUE = "#063B70"          # measured: rgb(6,59,112)
SLIDE_W, SLIDE_H = 2000, 1125
PDF_W_PT, PDF_H_PT = 1440, 810   # page size of the reference deck

# ---------------------------------------------------------------------------------------
# geometry (2000x1125 space) measured on the reference deck
# ---------------------------------------------------------------------------------------
PANEL = (27.3, 21.3, 1972.1, 1103.7)   # white rounded panel of the content slides
PANEL_RADIUS = 13
LOGO_WHITE = dict(left=1785.4, top=944.0, width=192.6)     # visible-shape box, dark slides
LOGO_COLOR = dict(left=1759.5, top=916.4, width=188.4)     # visible-shape box, content slides
LOGO_BIG = dict(left=710.0, top=326.3, width=581.3)        # logo-only slide
LOGO_ZONE = (1735, 905)                                    # text/images keep out of x>1735,y>905
CONTENT_BOTTOM = 1050
LEFT_COL = (112.5, 962.5)
RIGHT_COL = (1000.0, 1887.5)

# ---------------------------------------------------------------------------------------
# inline markup
# ---------------------------------------------------------------------------------------
_BOLD = re.compile(r"\*\*(.+?)\*\*", re.S)
_ITAL = re.compile(r"(?<![\*\w])\*(?![\s\*])(.+?)(?<![\s\*])\*(?![\*\w])", re.S)
_SUP = re.compile(r"\^\{(.+?)\}")
_SUB = re.compile(r"_\{(.+?)\}")


def md(text: Any) -> str:
    """Escape text and convert the tiny inline markup to HTML."""
    t = html.escape(str(text), quote=False)
    t = _BOLD.sub(r"<b>\1</b>", t)
    t = _ITAL.sub(r"<i>\1</i>", t)
    t = _SUP.sub(r"<sup>\1</sup>", t)
    t = _SUB.sub(r"<sub>\1</sub>", t)
    return t.replace("\n", "<br>")


def _attr(v: Any) -> str:
    return html.escape(str(v), quote=True)


def _box(x0, y0, x1, y1) -> str:
    return ",".join(str(v) for v in (x0, y0, x1, y1))


# ---------------------------------------------------------------------------------------
# image preparation (EXIF orientation, downscale huge photos)
# ---------------------------------------------------------------------------------------
class _Images:
    def __init__(self, workdir: Path, base_dir: Path, max_px: int = 2600):
        self.work, self.base, self.max_px = workdir, base_dir, max_px
        self.cache: dict[str, str] = {}

    def uri(self, path: str | os.PathLike) -> str:
        from PIL import Image, ImageOps

        p = Path(path)
        if not p.is_absolute():
            for cand in (self.base / p, Path.cwd() / p, HERE / p):
                if cand.exists():
                    p = cand
                    break
        p = p.resolve()
        if not p.exists():
            raise FileNotFoundError(f"image not found: {path}")
        key = str(p)
        if key in self.cache:
            return self.cache[key]
        with Image.open(p) as im:
            orient = im.getexif().get(0x0112, 1) if hasattr(im, "getexif") else 1
            big = max(im.size) > self.max_px
            if orient == 1 and not big:
                out = p
            else:
                im = ImageOps.exif_transpose(im)
                if big:
                    r = self.max_px / max(im.size)
                    im = im.resize((round(im.width * r), round(im.height * r)), Image.LANCZOS)
                has_alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
                out = self.work / f"img{len(self.cache)}{'.png' if has_alpha else '.jpg'}"
                if has_alpha:
                    im.convert("RGBA").save(out)
                else:
                    im.convert("RGB").save(out, quality=92)
        self.cache[key] = out.as_uri()
        return self.cache[key]


# ---------------------------------------------------------------------------------------
# HTML building blocks
# ---------------------------------------------------------------------------------------
def _body_items(s: dict) -> list:
    """Normalise paragraphs / bullets / body into a list: str = paragraph, list = bullet list."""
    if "body" in s:
        return list(s["body"])
    items: list = list(s.get("paragraphs", []))
    if s.get("bullets"):
        items.append(list(s["bullets"]))
    return items


def _body_html(items: list) -> str:
    out = []
    for it in items:
        if isinstance(it, (list, tuple)):
            out.append("<ul>" + "".join(f"<li>{md(x)}</li>" for x in it) + "</ul>")
        elif isinstance(it, dict):          # {"text": ..., "gap": lines-after (default 1)}
            gap = it.get("gap", 1)
            out.append(f'<p style="margin-bottom:calc(var(--lh)*{gap}em)">{md(it["text"])}</p>')
        else:
            out.append(f"<p>{md(it)}</p>")
    return "".join(out)


def _tbox(box, inner_html, *, vmax=37.5, vmin=12, valign="top", justify=True, lh=1.389,
          logo=True, cls="", color=None, spaced=False, align=None) -> str:
    """Auto-fitting text box. `box` may use the symbol 'T' for the content top."""
    style = f"color:{color};" if color else ""
    classes = "tbox " + ("j " if justify else "") + ("sp " if spaced else "") + cls
    al = f' data-align="{align}"' if align else ""
    return (f'<div class="{classes}" data-fit data-box="{_attr(box)}" data-max="{vmax}" data-min="{vmin}" '
            f'data-valign="{valign}" data-lh="{lh}" data-logo="{int(logo)}"{al} style="{style}">'
            f'<div class="inner">{inner_html}</div></div>')


def _fig(boxes, img_uri, *, caption=None, cap_size=25, cap_align="center", valign="middle",
         max_up=4.0, cap_gap=22) -> str:
    cap = ""
    if caption:
        cap = (f'<div class="cap" style="font-size:{cap_size}px;text-align:{cap_align}">'
               + "<br>".join(md(c) for c in ([caption] if isinstance(caption, str) else caption)) + "</div>")
    return (f'<div class="fig" data-boxes="{_attr(json.dumps(boxes))}" data-valign="{valign}" '
            f'data-maxup="{max_up}" data-capgap="{cap_gap}"><img src="{_attr(img_uri)}">{cap}</div>')


def _right_boxes(x0=RIGHT_COL[0]):
    """Candidate boxes for a figure in the right column (one of them keeps clear of the logo)."""
    return [[x0, "T", RIGHT_COL[1], LOGO_ZONE[1] - 10], [x0, "T", LOGO_ZONE[0], CONTENT_BOTTOM]]


def _frame(inner: str, title: str, number, logo_uri: str, title_size=None) -> str:
    """White rounded panel on the blue background + title with rule + logo + page number."""
    sz = f' data-size="{title_size}"' if title_size else ""
    return (
        '<div class="panel"></div>'
        f'<div class="title ct"{sz}>{md(title)}</div><div class="rule"></div>'
        f"{inner}"
        f'<img class="logo logoc" src="{logo_uri}">'
        + (f'<div class="num blue">{html.escape(str(number))}</div>' if number not in (None, False) else "")
    )


def _dark_num(number) -> str:
    return f'<div class="num white">{html.escape(str(number))}</div>' if number not in (None, False) else ""


# ---------------------------------------------------------------------------------------
# layouts
# ---------------------------------------------------------------------------------------
def _l_title(s, ctx):
    uri = ctx.images.uri(s["bg_image"]) if s.get("bg_image") else None
    bg = (f'<div class="photobg"></div><img class="photo" src="{_attr(uri)}">' if uri else "")
    names = "".join(f"<div><span>{md(n)}</span></div>" for n in s.get("names", []))
    return (
        f'{bg}<div class="t1" data-fit-lines="{s.get("max_lines", 3)}" data-size="{s.get("title_size", 125)}">'
        f'<span>{md(s["title"])}</span></div><div class="t1rule"></div>'
        f'<div class="names">{names}</div>'
        f'<img class="logo logow" src="{ctx.logo_white}">' + _dark_num(ctx.number)
    ), "dark" if not uri else "photo"


def _l_section(s, ctx):
    return (
        f'<div class="t3" data-fit-lines="{s.get("max_lines", 3)}" data-size="{s.get("title_size", 125)}">'
        f'<span>{md(s["title"])}</span></div><div class="rule9" style="top:679.15px"></div>'
        f'<img class="logo logow" src="{ctx.logo_white}">' + _dark_num(ctx.number)
    ), "dark"


def _split_columns(sections: list[dict], explicit=None):
    if explicit:
        return [[sections[i] for i in col] for col in explicit]
    weights = [len(sec.get("bullets", [])) + 2.5 for sec in sections]
    best, best_k = None, 1
    for k in range(1, len(sections) + 1):
        m = max(sum(weights[:k]), sum(weights[k:]))
        if best is None or m <= best:
            best, best_k = m, k
    return [sections[:best_k], sections[best_k:]]


def _l_summary(s, ctx):
    sections = s["sections"]
    cols = _split_columns(sections, s.get("columns"))
    numbered = s.get("numbered", True)
    boxes = [(133.3 - 0.0, 351.7, 1060.0, CONTENT_BOTTOM), (1083.7, 351.7, 1915.0, CONTENT_BOTTOM)]
    out = []
    n = 0
    for ci, col in enumerate(cols[:2]):
        parts = []
        for sec in col:
            n += 1
            num = f'<span class="sn">{n}.</span>' if numbered else ""
            parts.append(f'<div class="sec"><div class="sh">{num}<b>{md(sec["heading"])}</b></div><ul>'
                         + "".join(f"<li>{md(b)}</li>" for b in sec.get("bullets", [])) + "</ul></div>")
        b = boxes[ci]
        out.append(
            f'<div class="tbox sumcol" data-fit data-box="{_box(*b)}" data-max="1" data-min="0.45" '
            f'data-valign="top" data-lh="1.385" data-logo="{1 if ci == 1 else 0}" data-unit="1" '
            f'style="color:#fff"><div class="inner">{"".join(parts)}</div></div>'
        )
    return (
        f'<div class="t2">{md(s.get("title", "Sumário:"))}</div><div class="rule9" style="top:167.35px"></div>'
        + "".join(out) + f'<img class="logo logow" src="{ctx.logo_white}">' + _dark_num(ctx.number)
    ), "dark"


def _text_layout(s, ctx, *, box, valign="top", vmax=None, justify=True):
    body = _body_html(_body_items(s))
    return _tbox(box, body, vmax=s.get("font", vmax or 37.5), valign=s.get("valign", valign),
                 justify=s.get("justify", justify), spaced=s.get("bullets_spaced", False))


def _l_text(s, ctx):
    box = _box(162.5, "T+30", 1837.5, CONTENT_BOTTOM)
    return _frame(_text_layout(s, ctx, box=box, valign="middle", justify=False), s["title"], ctx.number,
                  ctx.logo_color, s.get("title_size")), "panel"


def _l_text_image_right(s, ctx):
    t = _text_layout(s, ctx, box=_box(LEFT_COL[0], "T", LEFT_COL[1], CONTENT_BOTTOM))
    f = _fig(_right_boxes(), ctx.images.uri(s["image"]), caption=s.get("image_caption"),
             valign=s.get("image_valign", "middle"))
    return _frame(t + f, s["title"], ctx.number, ctx.logo_color, s.get("title_size")), "panel"


def _l_image_text(s, ctx):
    f = _fig([[LEFT_COL[0], "T", LEFT_COL[1], CONTENT_BOTTOM]], ctx.images.uri(s["image"]),
             caption=s.get("image_caption"), valign=s.get("image_valign", "middle"))
    t = _text_layout(s, ctx, box=_box(RIGHT_COL[0], "T", RIGHT_COL[1], CONTENT_BOTTOM),
                     valign=s.get("valign", "top"))
    return _frame(f + t, s["title"], ctx.number, ctx.logo_color, s.get("title_size")), "panel"


def _l_image(s, ctx):
    boxes = [[112.5, "T", 1887.5, LOGO_ZONE[1] - 10], [112.5, "T", LOGO_ZONE[0], CONTENT_BOTTOM]]
    f = _fig(boxes, ctx.images.uri(s["image"]), caption=s.get("caption"), cap_size=s.get("caption_size", 25))
    return _frame(f, s["title"], ctx.number, ctx.logo_color, s.get("title_size")), "panel"


def _l_table(s, ctx):
    rows = s["rows"]
    ncol = max(len(r) for r in rows)
    tw = s.get("table_width") or (1055.3 if ncol == 2 else min(1650.0, 525.0 * ncol))
    widths = s.get("col_widths") or ([0.3785, 0.6215] if ncol == 2 else [1 / ncol] * ncol)
    tot = sum(widths)
    cg = "".join(f'<col style="width:{100 * w / tot:.3f}%">' for w in widths)
    head = s.get("header", False)
    first_bold = s.get("first_col_bold", True)
    trs = []
    for ri, r in enumerate(rows):
        tds = []
        for ci in range(ncol):
            txt = r[ci] if ci < len(r) else ""
            bold = (head and ri == 0) or (first_bold and ci == 0)
            tds.append(f'<td class="{"b" if bold else ""}">{md(txt)}</td>')
        trs.append("<tr>" + "".join(tds) + "</tr>")
    tbl = f'<table class="tbl"><colgroup>{cg}</colgroup>{"".join(trs)}</table>'
    x0 = 999.5 - tw / 2
    x1 = x0 + tw
    bottom = CONTENT_BOTTOM if x1 <= LOGO_ZONE[0] else LOGO_ZONE[1] - 10      # wide tables stay above the logo
    box = _box(round(x0, 1), "T+81", round(x1, 1), bottom)
    t = _tbox(box, tbl, vmax=s.get("font", 25), valign="top", justify=False, lh=1.376, logo=False, cls="tblbox")
    return _frame(t, s["title"], ctx.number, ctx.logo_color, s.get("title_size")), "panel"


def _l_images_caption(s, ctx):
    imgs = s["images"]
    n = len(imgs)
    x0, x1, gap = 80.0, 1920.0, 40.0
    cw = (x1 - x0 - gap * (n - 1)) / n
    figs = []
    for i, im in enumerate(imgs):
        path, cap = (im["path"], im.get("caption")) if isinstance(im, dict) else (im, None)
        bx = x0 + i * (cw + gap)
        figs.append(_fig([[round(bx, 1), "T", round(bx + cw, 1), s.get("images_bottom", 845)]],
                         ctx.images.uri(path), caption=cap, valign="middle"))
    cap = s.get("caption")
    capbox = ""
    if cap:
        paras = [cap] if isinstance(cap, str) else list(cap)
        capbox = _tbox(_box(328, s.get("images_bottom", 845) + 20, 1672, CONTENT_BOTTOM),
                       "".join(f"<p>{md(p)}</p>" for p in paras), vmax=s.get("font", 37.5), justify=False,
                       valign="top")
    return _frame("".join(figs) + capbox, s["title"], ctx.number, ctx.logo_color, s.get("title_size")), "panel"


def _l_text_figure_caption(s, ctx):
    t = _tbox(_box(LEFT_COL[0], "T+30", 1110, CONTENT_BOTTOM), _body_html(_body_items(s)),
              vmax=s.get("font", 37.5), valign=s.get("valign", "top"), justify=s.get("justify", True))
    f = _fig([[1150, "T", RIGHT_COL[1], LOGO_ZONE[1] - 10], [1150, "T", LOGO_ZONE[0], CONTENT_BOTTOM]],
             ctx.images.uri(s["image"]), caption=s.get("caption"), cap_size=s.get("caption_size", 20.8),
             cap_align="left", valign=s.get("image_valign", "top"), cap_gap=30)
    return _frame(t + f, s["title"], ctx.number, ctx.logo_color, s.get("title_size")), "panel"


def _l_references(s, ctx):
    body = "".join(f"<p>{md(r)}</p>" for r in s["refs"])
    t = _tbox(_box(162.5, "T+30", 1850, CONTENT_BOTTOM), body, vmax=s.get("font", 32.3), valign="top",
              justify=False, lh=1.19)
    return _frame(t, s.get("title", "Referências"), ctx.number, ctx.logo_color, s.get("title_size")), "panel"


def _l_thanks(s, ctx):
    return (f'<div class="thanks" data-fit-lines="1" data-size="200">{md(s.get("title", "OBRIGADO!"))}</div>'
            + _dark_num(ctx.number)), "dark"


def _l_logo(s, ctx):
    return (f'<img class="logo" style="left:{LOGO_BIG["left"]}px;top:{LOGO_BIG["top"]}px;width:{LOGO_BIG["width"]}px" '
            f'src="{ctx.logo_white}">' + _dark_num(ctx.number)), "dark"


def _l_blank(s, ctx):
    return "", "dark"


LAYOUTS: dict[str, Any] = {
    "title": _l_title,
    "summary": _l_summary,
    "section": _l_section,
    "text": _l_text,
    "text_image_right": _l_text_image_right,
    "image_text": _l_image_text,
    "image": _l_image,
    "table": _l_table,
    "images_caption": _l_images_caption,
    "text_figure_caption": _l_text_figure_caption,
    "references": _l_references,
    "thanks": _l_thanks,
    "logo": _l_logo,
    "blank": _l_blank,
}

LAYOUT_DOC = """\
common fields (all layouts): layout, number (None=auto 1..N, False=hide, or any string)
title            title, names[list], bg_image(path, optional), title_size, max_lines
summary          title("Sumário:"), sections[{heading, bullets[]}], columns([[0,1],[2]] optional), numbered
section          title, title_size, max_lines
text             title, paragraphs[] / bullets[] / body[] (str=paragraph, list=bullet list, dict(text, gap)=paragraph
                 with custom gap in lines), valign("middle"), justify(False: left-aligned like the original), font
text_image_right title, paragraphs/bullets/body, image, image_caption, valign, image_valign, justify(True), font
image_text       title, image, image_caption, paragraphs/bullets/body, valign, image_valign, font
image            title, image, caption, caption_size
table            title, rows[[...]], header(bool), first_col_bold(bool), col_widths[], table_width, font
images_caption  title, images[path | {path, caption}], caption(str|list), images_bottom, font
text_figure_caption title, paragraphs/bullets/body, image, caption(str|list), caption_size, valign
references       title("Referências"), refs[str], font
thanks           title("OBRIGADO!")
logo             (white logo centred)
blank            (solid blue, no number unless given)
all content layouts also accept: title_size (default 97.2 px), bullets_spaced (blank line between bullets)
"""

# ---------------------------------------------------------------------------------------
# CSS / JS
# ---------------------------------------------------------------------------------------
CSS = r"""
@font-face{font-family:'Open Sans';font-weight:400;font-style:normal;src:url('%(f_reg)s')}
@font-face{font-family:'Open Sans';font-weight:700;font-style:normal;src:url('%(f_bold)s')}
@font-face{font-family:'Open Sans';font-weight:400;font-style:italic;src:url('%(f_ital)s')}
@font-face{font-family:'Open Sans';font-weight:700;font-style:italic;src:url('%(f_bi)s')}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:#fff}
.slide{position:relative;width:2000px;height:1125px;overflow:hidden;background:#063B70;
  font-family:'Open Sans',sans-serif;break-after:page;page-break-after:always;color:#fff;
  -webkit-print-color-adjust:exact;print-color-adjust:exact;
  text-rendering:geometricPrecision;font-kerning:none;font-variant-ligatures:none;font-feature-settings:'kern' 0,'liga' 0,'clig' 0}
.slide:last-child{break-after:auto;page-break-after:auto}
.slide>*{position:absolute}
.photobg{left:0;top:0;width:2000px;height:1125px;background:rgb(99,135,167)}
.photo{left:0;top:0;width:2000px;height:1125px;object-fit:cover;opacity:.232}
.panel{left:27.3px;top:21.3px;width:1944.8px;height:1082.4px;background:#fff;border-radius:13px}
.title{font-weight:700;color:#063B70;text-align:center;line-height:1.393;font-size:97.2px}
.title.ct{left:112.5px;top:35.9px;width:1698px}
.rule{left:112.5px;top:160px;width:1712.4px;height:4.17px;background:#063B70}
.rule9{left:112.5px;width:1775px;height:12.5px;background:#fff}
.num{left:37.5px;top:1016.2px;font-weight:700;font-size:55.6px;line-height:normal;white-space:nowrap}
.num.blue{color:#063B70}.num.white{color:#fff}
.logo{height:auto}
.logow{left:%(wl)spx;top:%(wt)spx;width:%(ww)spx}
.logoc{left:%(cl)spx;top:%(ct)spx;width:%(cw)spx}
/* dark slides */
.t1{left:75px;width:1850px;bottom:432.3px;text-align:center;font-weight:700;font-size:125px;line-height:1.4}
.t1rule{top:675.55px;height:12.5px;background:#fff}
.names{left:0;width:2000px;bottom:67.6px;text-align:center;font-weight:700;font-size:43.4px;line-height:1.392}
.t3{left:75px;width:1850px;bottom:476.6px;text-align:center;font-weight:700;font-size:125px;line-height:1.4}
.t2{left:0;width:2000px;top:15.7px;text-align:center;font-weight:700;font-size:125px;line-height:1.4}
.thanks{left:75px;width:1850px;top:424.8px;text-align:center;font-weight:700;font-size:200px;line-height:normal;white-space:nowrap}
/* text boxes */
.tbox{overflow:hidden;color:#063B70;line-height:1.389;font-size:37.5px;text-align:left}
.tbox.j p,.tbox.j li{text-align:justify}
.tbox p{margin:0 0 calc(var(--lh)*1em)}
.tbox ul{list-style:none;margin:0 0 calc(var(--lh)*1em);padding:0}
.tbox li{position:relative;padding-left:1.7em}
.tbox li::before{content:'';position:absolute;left:.805em;top:calc(var(--lh)*.5em - .14em);width:.36em;height:.36em;
  border-radius:50%%;background:currentColor}
.tbox.sp li{margin-bottom:calc(var(--lh)*1em)}.tbox.sp li:last-child{margin-bottom:0}
.tbox .inner>:last-child{margin-bottom:0}
.tbox b{font-weight:700}
.excl{float:right}
/* summary */
.sumcol .sec{margin-bottom:1.385em}
.sumcol .sh{font-size:1.3489em;line-height:1.387;padding-left:7.7px}
.sumcol .sh .sn{display:inline-block;margin-right:3.7px}
.sumcol ul{margin:0;padding:0;list-style:none;font-size:1em}
.sumcol li{position:relative;padding-left:26.4px;font-size:1em;margin:0}
.sumcol li::before{content:'';position:absolute;left:0;top:.51em;width:.338em;height:.338em;border-radius:50%%;background:#fff}
.sumcol{font-size:27.8px}
/* table */
.tblbox{overflow:hidden}
.tbl{width:100%%;border-collapse:collapse;table-layout:fixed;border:4.17px solid #000;color:#063B70}
.tbl td{border:4.17px solid #000;padding:.956em .6em;text-align:center;vertical-align:middle;height:4.46em;
  word-wrap:break-word}
.tbl td.b{font-weight:700}
/* figures */
.fig{overflow:visible}
.fig img{display:block;position:absolute}
.fig .cap{position:absolute;color:#063B70;line-height:1.4}
"""

JS = r"""
(async () => {
  await document.fonts.ready;
  await Promise.all([...document.images].map(i => i.complete ? 0 : new Promise(r => { i.onload = i.onerror = r; })));
  const warn = [];
  const CBOT = 1050, LOGO = [1735, 905], GAP = 31;
  const num = (v, ctop) => {
    if (typeof v === 'number') return v;
    v = String(v).trim();
    if (v === 'T') return ctop;
    const m = v.match(/^T\+(-?[\d.]+)$/); if (m) return ctop + parseFloat(m[1]);
    return parseFloat(v);
  };
  const parseBox = (s, ctop) => s.split(',').map(v => num(v, ctop));
  const setBox = (el, b) => { el.style.left = b[0] + 'px'; el.style.top = b[1] + 'px';
    el.style.width = (b[2] - b[0]) + 'px'; el.style.height = (b[3] - b[1]) + 'px'; };
  const natural = (el) => {
    const p = el.cloneNode(true);
    p.style.cssText += ';position:absolute;left:0;top:0;width:auto;max-width:none;white-space:nowrap;visibility:hidden';
    el.parentNode.appendChild(p); const w = p.getBoundingClientRect().width; p.remove(); return w;
  };
  const lineCount = (el, size, lh) => Math.round(el.getBoundingClientRect().height / (size * lh));

  // shrink until <= maxLines lines (dark-slide titles) and no horizontal overflow
  const fitLines = (el, maxLines, lh) => {
    let size = parseFloat(el.dataset.size);
    el.style.fontSize = size + 'px';
    const W = el.getBoundingClientRect().width;
    let guard = 0;
    while (guard++ < 200 && size > 40 &&
           (lineCount(el, size, lh) > maxLines || el.scrollWidth > W + 1)) {
      size -= 1; el.style.fontSize = size + 'px';
    }
    return size;
  };

  const fitTitle = (s, t) => {
    const LH = 1.393, base = parseFloat(t.dataset.size || '97.2');
    let size = base;
    const forced = t.querySelector('br') !== null;
    let left = 112.5, width = 1698, rl = 112.5, rw = 1712.4;
    t.style.fontSize = size + 'px'; t.style.left = left + 'px'; t.style.width = width + 'px';
    const w1 = natural(t);
    if (!forced && w1 <= width) { /* single line, default box */ }
    else if (!forced && w1 <= 1850 / 0.95) {            // fits one line in the wide box (<= 5% shrink)
      left = 75; width = 1850; rl = 69.2; rw = 1854.6;
      if (w1 > 1850) { size = Math.floor(size * 1850 / w1 * 10) / 10; t.style.fontSize = size + 'px'; } }
    else {
      let guard = 0;
      while (guard++ < 100 && size > 50 && (lineCount(t, size, LH) > 2 || t.scrollWidth > width + 1)) {
        size -= 1; t.style.fontSize = size + 'px';
      }
    }
    t.style.left = left + 'px'; t.style.width = width + 'px'; t.style.fontSize = size + 'px';
    if (!forced && lineCount(t, size, LH) > 1 && w1 <= 1850 / 0.95) { size -= 0.2; t.style.fontSize = size + 'px'; }
    const rule = s.querySelector('.rule');
    const bottom = t.offsetTop + t.getBoundingClientRect().height;
    const ruleTop = bottom - 10.585 * size / 97.2;
    rule.style.left = rl + 'px'; rule.style.width = rw + 'px'; rule.style.top = ruleTop + 'px';
    return ruleTop + 2.085 + GAP;       // content top
  };

  const fitText = (el, ctop) => {
    const b = parseBox(el.dataset.box, ctop);
    setBox(el, b);
    const inner = el.querySelector('.inner');
    const unit = el.dataset.unit === '1';
    const max = parseFloat(el.dataset.max), min = parseFloat(el.dataset.min || '12');
    const lh = parseFloat(el.dataset.lh || '1.389');
    el.style.setProperty('--lh', lh);
    el.style.lineHeight = lh;
    const H = b[3] - b[1], W = b[2] - b[0];
    if (el.dataset.logo === '1' && b[2] > LOGO[0] && b[3] > LOGO[1]) {
      const ex = document.createElement('div'); ex.className = 'excl';
      const P = Math.max(0, (LOGO[1] - b[1]) / H * 100);
      ex.style.cssText = `width:${b[2] - LOGO[0]}px;height:${H}px;shape-outside:polygon(0 ${P}%,100% ${P}%,100% 100%,0 100%)`;
      el.insertBefore(ex, inner);
    }
    const base = unit ? 27.8 : 1;       // summary boxes scale a factor on 27.8px
    const setSize = (v) => { el.style.fontSize = (unit ? v * 27.8 : v) + 'px'; };
    const fits = (v) => { setSize(v); inner.style.marginTop = '0px';
      const h = inner.getBoundingClientRect().height;
      return h <= H + 0.5 && inner.scrollWidth <= W + 1; };
    let best = min;
    if (fits(max)) best = max;
    else { let lo = min, hi = max;
      for (let i = 0; i < 26; i++) { const mid = (lo + hi) / 2; if (fits(mid)) { best = mid; lo = mid; } else hi = mid; }
      if (!fits(best)) warn.push('text does not fit even at min size: ' + (inner.textContent || '').slice(0, 40)); }
    setSize(best);
    if (el.dataset.valign === 'middle') {
      const h = inner.getBoundingClientRect().height;
      inner.style.marginTop = Math.max(0, (H - h) / 2) + 'px';
    }
    return best;
  };

  const placeFig = (f, ctop) => {
    const boxes = JSON.parse(f.dataset.boxes).map(b => b.map(v => num(v, ctop)));
    const img = f.querySelector('img'), cap = f.querySelector('.cap');
    const nw = img.naturalWidth, nh = img.naturalHeight;
    const maxUp = parseFloat(f.dataset.maxup || '4'), gap = parseFloat(f.dataset.capgap || '22');
    let best = null;
    for (const b of boxes) {
      const Wb = b[2] - b[0], Hb = b[3] - b[1];
      let capH = 0;
      if (cap) { cap.style.width = Wb + 'px'; capH = cap.getBoundingClientRect().height + gap; }
      const s = Math.min(Wb / nw, (Hb - capH) / nh, maxUp);
      if (s <= 0) continue;
      const area = s * s * nw * nh;
      if (!best || area > best.area) best = { b, s, area, capH, Wb, Hb };
    }
    if (!best) { warn.push('figure does not fit'); return; }
    const { b, s, capH, Wb, Hb } = best;
    const dw = nw * s, dh = nh * s;
    const total = dh + capH;
    const top = f.dataset.valign === 'top' ? b[1] : b[1] + (Hb - total) / 2;
    f.style.left = '0px'; f.style.top = '0px'; f.style.width = '0px'; f.style.height = '0px';
    img.style.width = dw + 'px'; img.style.height = dh + 'px';
    img.style.left = (b[0] + (Wb - dw) / 2) + 'px'; img.style.top = top + 'px';
    if (cap) { cap.style.left = b[0] + 'px'; cap.style.width = Wb + 'px'; cap.style.top = (top + dh + gap) + 'px'; }
  };

  for (const s of document.querySelectorAll('.slide')) {
    let ctop = 0;
    const t = s.querySelector('.title.ct');
    if (t) ctop = fitTitle(s, t);
    for (const el of s.querySelectorAll('[data-fit-lines]')) {
      const isThanks = el.classList.contains('thanks');
      const lh = isThanks ? 1.362 : 1.4;
      const size = fitLines(el, parseInt(el.dataset.fitLines), lh);
      if (el.classList.contains('t1')) {   // rule = widest line + 80
        const r = document.createRange(); r.selectNodeContents(el);
        const w = Math.max(...[...r.getClientRects()].map(x => x.width));
        const rule = s.querySelector('.t1rule');
        rule.style.width = (w + 80) + 'px'; rule.style.left = (1000 - (w + 80) / 2) + 'px';
      }
    }
    // box strings may contain T+n
    for (const el of s.querySelectorAll('[data-fit]')) fitText(el, ctop);
    for (const f of s.querySelectorAll('.fig')) placeFig(f, ctop);
    // names block width guard (title slide)
    const names = s.querySelector('.names');
    if (names) {
      const widest = () => Math.max(0, ...[...names.querySelectorAll('span')].map(x => x.getBoundingClientRect().width));
      let sz = 43.4; while (widest() > 1700 && sz > 20) { sz -= 1; names.style.fontSize = sz + 'px'; }
    }
  }
  window.__warn = warn; window.__ready = true;
})();
"""


# ---------------------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------------------
class _Ctx:
    def __init__(self, images, number):
        self.images = images
        self.number = number
        self.logo_white = (ASSETS / "ufcirj_white.png").as_uri()
        self.logo_color = (ASSETS / "ufcirj_color.png").as_uri()


def render_html(spec: list[dict], workdir: Path, base_dir: Path | None = None) -> str:
    """Return the complete HTML document for `spec`."""
    base_dir = Path(base_dir) if base_dir else Path.cwd()
    images = _Images(workdir, base_dir)
    slides = []
    for i, s in enumerate(spec):
        layout = s.get("layout")
        if layout not in LAYOUTS:
            raise ValueError(f"slide {i + 1}: unknown layout {layout!r}; choose one of {sorted(LAYOUTS)}")
        auto = None if layout == "blank" else i + 1
        number = s.get("number", auto)
        ctx = _Ctx(images, number)
        inner, kind = LAYOUTS[layout](s, ctx)
        slides.append(f'<section class="slide k-{kind} l-{layout}">{inner}</section>')
    css = CSS % dict(
        f_reg=(FONTS / "OpenSans-Regular.ttf").as_uri(), f_bold=(FONTS / "OpenSans-Bold.ttf").as_uri(),
        f_ital=(FONTS / "OpenSans-Italic.ttf").as_uri(), f_bi=(FONTS / "OpenSans-BoldItalic.ttf").as_uri(),
        wl=LOGO_WHITE["left"], wt=LOGO_WHITE["top"], ww=LOGO_WHITE["width"],
        cl=LOGO_COLOR["left"], ct=LOGO_COLOR["top"], cw=LOGO_COLOR["width"],
    )
    return (f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><style>{css}</style></head>'
            f"<body>{''.join(slides)}<script>{JS}</script></body></html>")


def _find_chromium() -> str | None:
    env = os.environ.get("CHROMIUM_PATH")
    if env and Path(env).exists():
        return env
    root = Path.home() / ".cache" / "ms-playwright"
    cands = sorted(root.glob("chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"),
                   reverse=True)
    cands += sorted(root.glob("chromium-*/chrome-linux64/chrome"), reverse=True)
    for c in cands:
        if c.exists():
            return str(c)
    return None


def build(spec: list[dict], out_pdf: str | os.PathLike, *, keep_html: bool = False,
          base_dir: str | os.PathLike | None = None, quiet: bool = False) -> str:
    """Render `spec` (list of slide dicts) to `out_pdf` (1440x810 pt pages). Returns the pdf path."""
    from playwright.sync_api import sync_playwright

    out_pdf = Path(out_pdf).resolve()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="slides_") as td:
        work = Path(td)
        doc = render_html(spec, work, Path(base_dir) if base_dir else Path.cwd())
        html_path = work / "deck.html"
        html_path.write_text(doc, encoding="utf-8")
        with sync_playwright() as p:
            exe = _find_chromium()
            try:
                browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
            except Exception:
                browser = p.chromium.launch(executable_path=exe, args=["--headless=new"]) if exe else None
                if browser is None:
                    raise
            page = browser.new_page(viewport={"width": SLIDE_W, "height": SLIDE_H})
            page.goto(html_path.as_uri())
            page.wait_for_function("window.__ready === true", timeout=120_000)
            warns = page.evaluate("window.__warn")
            if warns and not quiet:
                for w in warns:
                    print("WARNING:", w, file=sys.stderr)
            page.pdf(path=str(out_pdf), width=f"{PDF_W_PT / 0.75:.0f}px", height=f"{PDF_H_PT / 0.75:.0f}px",
                     scale=PDF_W_PT / 0.75 / SLIDE_W, print_background=True,
                     margin=dict(top="0", right="0", bottom="0", left="0"))
            browser.close()
        if keep_html:
            shutil.copy(html_path, out_pdf.with_suffix(".html"))
    return str(out_pdf)


def render_png(pdf: str | os.PathLike, outdir: str | os.PathLike, dpi: int = 100, prefix: str = "s") -> list[str]:
    """Rasterise a pdf to PNGs (100 dpi == 2000x1125 px) with PyMuPDF."""
    import pymupdf

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    with pymupdf.open(str(pdf)) as d:
        for i, pg in enumerate(d, 1):
            p = outdir / f"{prefix}-{i:02d}.png"
            pg.get_pixmap(dpi=dpi).save(p)
            paths.append(str(p))
    return paths


def _load_spec(path: str) -> list[dict]:
    if path.endswith(".json"):
        return json.loads(Path(path).read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("user_spec", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).resolve().parent))
    spec.loader.exec_module(mod)
    if hasattr(mod, "build_spec"):
        return mod.build_spec()
    return mod.SPEC


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("spec", nargs="?", help="spec .py (SPEC list or build_spec()) or .json")
    ap.add_argument("out", nargs="?", help="output pdf")
    ap.add_argument("--png", metavar="DIR", help="also write 2000x1125 PNGs of every slide")
    ap.add_argument("--html", action="store_true", help="keep the intermediate HTML next to the pdf")
    ap.add_argument("--layouts", action="store_true", help="print layouts and their fields")
    a = ap.parse_args(argv)
    if a.layouts:
        print(LAYOUT_DOC)
        return 0
    if not a.spec or not a.out:
        ap.error("spec and out are required")
    spec = _load_spec(a.spec)
    pdf = build(spec, a.out, keep_html=a.html, base_dir=Path(a.spec).resolve().parent)
    print(pdf)
    if a.png:
        render_png(pdf, a.png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
