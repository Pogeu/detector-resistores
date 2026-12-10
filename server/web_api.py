"""API HTTP em memória do Resistor Lens, baseada no pacote ``resistor-reader``.

Mantém o contrato do serviço anterior (``GET /health`` e ``POST /api/analyze`` com o campo
multipart ``image``), de modo que o site ``resistor-lens.pogeu.com`` funciona sem alterações.
A imagem é decodificada em memória e descartada ao fim da requisição; nada é gravado em disco.

Variáveis de ambiente:
  RESISTOR_API_HOST / RESISTOR_API_PORT   endereço de escuta (padrão 0.0.0.0:8091)
  RESISTOR_DEVICE                          auto | cpu | índice da GPU (ex.: 0)
  RESISTOR_READER_WEIGHTS                  pasta com resistor_detector.pt e band_segmenter.pt
  RESISTOR_READER_CONF                     confiança mínima do detector (padrão 0.20)
  RESISTOR_READER_OK_THR                   limiar do status ``ok`` (padrão 0.80)
  RESISTOR_READER_RESCUE                   1 (padrão) tenta a leitura de 1 passada quando a 2ª sai ilegível
  RESISTOR_READER_AUTO_SCALE               lado (px) das caixas acima do qual a imagem é reduzida (padrão 450; 0 desliga)
  RESISTOR_READER_AUTO_TARGET              lado alvo (px) após a redução (padrão 200)
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "resistor-reader" / "src"))
os.environ.setdefault("RESISTOR_READER_WEIGHTS", str(ROOT / "resistor-reader" / "weights"))

from resistor_reader.codes import format_ohms  # noqa: E402
from resistor_reader.pipeline import ResistorPipeline  # noqa: E402
from resistor_reader.reader import ReaderCfg  # noqa: E402

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_SIDE = 6000
PORT = int(os.environ.get("RESISTOR_API_PORT", "8091"))
SERVICE = "resistor-api"
MODEL = "resistor-reader 1.0"


def _devices() -> tuple[str | None, str | int | None]:
    """Converte RESISTOR_DEVICE em (dispositivo do segmentador, dispositivo do detector)."""
    raw = os.environ.get("RESISTOR_DEVICE", "auto").strip().lower()
    if raw in ("", "auto"):
        return None, None
    if raw == "cpu":
        return "cpu", "cpu"
    idx = int(raw.replace("cuda:", ""))
    return f"cuda:{idx}", idx


class Analyzer:
    """Pipeline único compartilhado entre as requisições (a inferência é serializada por um lock)."""

    def __init__(self) -> None:
        seg_dev, det_dev = _devices()
        self.device = seg_dev or "auto"
        self.pipeline = ResistorPipeline(
            det_conf=float(os.environ.get("RESISTOR_READER_CONF", "0.20")),
            reader_cfg=ReaderCfg(ok_thr=float(os.environ.get("RESISTOR_READER_OK_THR", "0.80")),
                                 rescue=os.environ.get("RESISTOR_READER_RESCUE", "1") not in ("0", "false", "no")),
            device=seg_dev,
            auto_scale=float(os.environ.get("RESISTOR_READER_AUTO_SCALE", "450")) or None,
            auto_target=float(os.environ.get("RESISTOR_READER_AUTO_TARGET", "200")),
        )
        if det_dev is not None and self.pipeline.det is not None:
            self.pipeline.det.device = det_dev
        self.lock = threading.Lock()
        print(f"[{SERVICE}] {MODEL} device={self.device}", flush=True)

    def analyze(self, image_bgr: np.ndarray) -> dict[str, Any]:
        started = time.perf_counter()
        rgb = image_bgr[..., ::-1].copy()
        with self.lock:
            res = self.pipeline.run(rgb)
        records = []
        for index, r in enumerate(res.readings, start=1):
            readable = r.status != "ilegivel" and r.ohms is not None
            x1, y1, x2, y2 = (int(round(v)) for v in r.box)
            records.append({
                "id": index,
                "bbox": [x1, y1, x2, y2],
                "value_ohms": float(r.ohms) if readable else None,
                "value": format_ohms(r.ohms) if readable else None,
                "tolerance_pct": r.tol if readable else None,
                "bands": list(r.colors),
                "labelsText": " · ".join(r.colors),
                "confidence": float(r.confidence),
                "status": r.status,
                "decoder": "resistor-reader",
                "n_bands": r.nbands,
                "alternatives": [
                    {"value_ohms": a["ohms"], "value": format_ohms(a["ohms"]), "tolerance_pct": a["tol"],
                     "n_bands": a["bands"], "probability": a["prob"]}
                    for a in r.alternatives[:3]
                ],
                "polygon": r.polygon,
                "angle_deg": r.angle,
            })
        return {
            "ok": True,
            "count": len(records),
            "n_ok": sum(r["status"] == "ok" for r in records),
            "n_review": sum(r["status"] == "revisar" for r in records),
            "results": records,
            "model": MODEL,
            "device": self.device,
            "processing_ms": round((time.perf_counter() - started) * 1000, 1),
        }


def _multipart_image(handler: BaseHTTPRequestHandler) -> bytes:
    content_length = int(handler.headers.get("Content-Length", "0"))
    if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
        raise ValueError("A imagem precisa ter entre 1 byte e 20 MB.")
    content_type = handler.headers.get("Content-Type", "")
    if not content_type.startswith("multipart/form-data") or "boundary=" not in content_type:
        raise ValueError("Envie a imagem como multipart/form-data.")
    boundary = content_type.split("boundary=", 1)[1].strip().strip('"').encode()
    body = handler.rfile.read(content_length)
    marker = b"--" + boundary
    for part in body.split(marker):
        if b'name="image"' not in part and b"name='image'" not in part:
            continue
        header_end = part.find(b"\r\n\r\n")
        if header_end < 0:
            continue
        payload = part[header_end + 4:]
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        if payload:
            return payload
    raise ValueError("O campo de imagem não foi encontrado.")


ANALYZER: Analyzer | None = None


class Handler(BaseHTTPRequestHandler):
    server_version = "ResistorLens/1.0"

    def _headers(self, status: int, content_type: str = "application/json; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def _json(self, payload: dict[str, Any], status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._headers(status)
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._headers(204)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._json({"ok": True, "service": SERVICE, "model": MODEL,
                        "device": ANALYZER.device if ANALYZER else None})
        else:
            self._json({"ok": False, "error": "rota não encontrada"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/analyze":
            self._json({"ok": False, "error": "rota não encontrada"}, 404)
            return
        try:
            raw = _multipart_image(self)
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Não consegui decodificar a imagem.")
            if max(image.shape[:2]) > MAX_SIDE:
                scale = MAX_SIDE / max(image.shape[:2])
                image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)),
                                   interpolation=cv2.INTER_AREA)
            result = ANALYZER.analyze(image) if ANALYZER else {"ok": False, "error": "pipeline indisponível"}
            del image, raw
            self._json(result)
        except ValueError as exc:
            self._json({"ok": False, "error": str(exc)}, 400)
        except Exception:
            traceback.print_exc()
            self._json({"ok": False, "error": "Erro interno durante a análise."}, 500)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[{SERVICE}] {format % args}", flush=True)


def main() -> None:
    global ANALYZER
    ANALYZER = Analyzer()
    host = os.environ.get("RESISTOR_API_HOST", "0.0.0.0")
    server = ThreadingHTTPServer((host, PORT), Handler)
    print(f"[{SERVICE}] listening on {host}:{PORT}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
