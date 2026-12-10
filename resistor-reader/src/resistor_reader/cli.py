"""Linha de comando: ``resistor-reader ler imagem.jpg [...] --saida resultados/``."""
from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2

from .codes import decode_bands, encode_value, format_ohms


def _cmd_read(a) -> int:
    from .pipeline import ResistorPipeline, write_outputs
    from .reader import ReaderCfg
    cfg = ReaderCfg(ok_thr=a.ok_thr, passes=a.passes)
    pipe = ResistorPipeline(a.seg, a.det, det_conf=a.conf, imgsz=a.imgsz, tile=a.tile, reader_cfg=cfg)
    files: list[str] = []
    for p in a.images:
        files += sorted(glob.glob(os.path.join(p, "*"))) if os.path.isdir(p) else [p]
    files = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))]
    if not files:
        print("nenhuma imagem encontrada", file=sys.stderr)
        return 2
    for f in files:
        bgr = cv2.imread(f)
        if bgr is None:
            print(f"{f}: nao foi possivel abrir", file=sys.stderr)
            continue
        rgb = bgr[..., ::-1].copy()
        res = pipe.run(rgb, f)
        print(f"{os.path.basename(f)}: {res.count} resistor(es) [{res.seconds:.2f}s]")
        for i, r in enumerate(res.readings, 1):
            alt = ""
            if r.status != "ok" and r.alternatives:
                alt = "  alt: " + ", ".join(f"{format_ohms(x['ohms'])} ±{x['tol']:g}% ({x['prob']:.2f})" for x in r.alternatives[:2])
            print(f"  {i:2d}. {r.label:>14s}  conf={r.confidence:.2f}  {r.status}{alt}")
        if a.saida:
            write_outputs(res, a.saida, rgb, annotate_img=not a.sem_imagem)
    return 0


def _cmd_video(a) -> int:
    import json
    from .pipeline import ResistorPipeline
    from .reader import ReaderCfg
    from .video import process_video
    pipe = ResistorPipeline(a.seg, a.det, det_conf=a.conf, imgsz=a.imgsz, tile=a.tile, reader_cfg=ReaderCfg(ok_thr=a.ok_thr))
    summ = process_video(pipe, a.video, a.saida, stride=a.stride, max_frames=a.max_frames, min_hits=a.min_hits)
    print(f"{len(summ)} resistor(es) rastreado(s)")
    for t in summ:
        print(f"  #{t['id']:2d} {t['label']:>14s}  conf={t['confidence']:.2f} {t['status']}  ({t['frames']} quadros)")
    if a.json:
        json.dump(summ, open(a.json, "w"), ensure_ascii=False, indent=2)
    return 0


def _cmd_decode(a) -> int:
    """Decodifica cores digitadas: resistor-reader cores marrom preto vermelho dourado."""
    from .codes import COLOR_ALIASES
    cols = [COLOR_ALIASES.get(c.lower(), c.lower()) for c in a.cores]
    r = decode_bands(cols)
    if r is None:
        print("combinacao invalida", file=sys.stderr)
        return 1
    print(f"{format_ohms(r[0])} ±{r[1]:g}%")
    return 0


def _cmd_encode(a) -> int:
    for nb in (4, 5):
        cols = encode_value(a.ohms, nb, a.tol)
        if cols:
            print(f"{nb} faixas: " + " - ".join(cols))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="resistor-reader", description="Contagem e leitura de valor de resistores em imagens")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ler", aliases=["read"], help="detecta e le resistores em imagens/pastas")
    r.add_argument("images", nargs="+")
    r.add_argument("--saida", "-o", help="pasta de saida (json, csv, imagem anotada)")
    r.add_argument("--seg", help="pesos do segmentador de faixas")
    r.add_argument("--det", help="pesos do detector")
    r.add_argument("--conf", type=float, default=0.20, help="confianca minima do detector")
    r.add_argument("--imgsz", type=int, default=960)
    r.add_argument("--tile", type=int, default=1024, help="lado do bloco p/ imagens grandes (0 desliga)")
    r.add_argument("--passes", type=int, default=2, choices=(1, 2))
    r.add_argument("--ok-thr", type=float, default=0.80, help="confianca minima p/ status ok")
    r.add_argument("--sem-imagem", action="store_true")
    r.set_defaults(fn=_cmd_read)
    v = sub.add_parser("video", help="rastreia e le resistores em um video (fusao temporal)")
    v.add_argument("video")
    v.add_argument("--saida", "-o", help="video anotado (mp4)")
    v.add_argument("--json", help="resumo por resistor (json)")
    v.add_argument("--stride", type=int, default=1, help="processa 1 a cada N quadros")
    v.add_argument("--max-frames", type=int, default=0)
    v.add_argument("--min-hits", type=int, default=3)
    for k, dflt in (("--seg", None), ("--det", None)):
        v.add_argument(k, default=dflt)
    v.add_argument("--conf", type=float, default=0.20)
    v.add_argument("--imgsz", type=int, default=960)
    v.add_argument("--tile", type=int, default=1024)
    v.add_argument("--ok-thr", type=float, default=0.80)
    v.set_defaults(fn=_cmd_video)
    d = sub.add_parser("cores", help="decodifica uma sequencia de cores (4 ou 5 faixas)")
    d.add_argument("cores", nargs="+")
    d.set_defaults(fn=_cmd_decode)
    e = sub.add_parser("codificar", help="mostra as faixas de um valor")
    e.add_argument("ohms", type=float)
    e.add_argument("--tol", type=float, default=5.0)
    e.set_defaults(fn=_cmd_encode)
    a = ap.parse_args(argv)
    if getattr(a, "tile", None) == 0:
        a.tile = None
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
