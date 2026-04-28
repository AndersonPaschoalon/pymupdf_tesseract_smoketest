"""
PyMuPDF + Tesseract — Smoke Test (Two-Stage)
=============================================

ETAPA A — Ground Truth
  PDF puramente digital. Extrai TODA a pagina como UM UNICO CHUNK de texto.

ETAPA B — Blind Draw (recebe o chunk do GT)
  Para cada PDF (A e B, ordem aleatoria):
    - if tem texto  -> digital (PyMuPDF nativo)
    - else          -> OCR     (Tesseract via get_textpage_ocr)
  Localiza o chunk extraido no GT dentro da pagina via search_for().
  Desenha uma bbox em torno da regiao encontrada.
  O resultado pode ser ruim — e so um teste.

Uso:
    python pymupdf_tesseract_smoke_test.py ground_truth.pdf pdf_a.pdf pdf_b.pdf
"""

import random
import sys
import time
import unicodedata
from pathlib import Path

import fitz  # PyMuPDF

# ─────────────────────────────────────────────
#  Configuracoes
# ─────────────────────────────────────────────
OCR_LANGUAGE = "por+eng"
OCR_DPI = 300
DIGITAL_THRESHOLD = 20

BBOX_COLOR = (0.9, 0.1, 0.1)
BBOX_WIDTH = 2.5
CHUNK_BG = (1.0, 0.95, 0.8)
CHUNK_OPACITY = 0.15


# ─────────────────────────────────────────────
#  Funcoes base
# ─────────────────────────────────────────────


def detect_mode(page: fitz.Page) -> str:
    raw = page.get_text("text").strip()
    if len(raw) >= DIGITAL_THRESHOLD:
        return "digital"
    return "ocr"


def compute_union_bbox(rects: list) -> fitz.Rect | None:
    if not rects:
        return None
    union = rects[0]
    for r in rects[1:]:
        union = union | r
    return union


def draw_bbox(page: fitz.Page, bbox: fitz.Rect, mode: str) -> None:
    page.draw_rect(
        bbox, color=CHUNK_BG, fill=CHUNK_BG, fill_opacity=CHUNK_OPACITY, width=0
    )
    page.draw_rect(bbox, color=BBOX_COLOR, width=BBOX_WIDTH)
    label = f"[CHUNK - modo: {mode.upper()}]"
    font_size = max(7, min(10, bbox.width / 30))
    page.insert_text(
        fitz.Point(bbox.x0 + 3, bbox.y0 + font_size + 2),
        label,
        fontsize=font_size,
        color=BBOX_COLOR,
        fontname="helv",
    )


# ─────────────────────────────────────────────
#  ETAPA A — Ground Truth
# ─────────────────────────────────────────────


def stage_a(gt_path: str) -> str:
    print(f"\n{'='*60}")
    print("  ETAPA A - Ground Truth")
    print(f"  Arquivo: {Path(gt_path).name}")
    print(f"{'='*60}")

    doc = fitz.open(gt_path)
    page = doc[0]

    # GT e sempre digital — extrai tudo como um unico chunk
    chunk_text = page.get_text("text").strip()

    print(f"  Chars extraidos : {len(chunk_text)}")
    print(f"\n  -- Chunk --------------------------------------------------")
    print(chunk_text[:800] + ("..." if len(chunk_text) > 800 else ""))
    print(f"  -----------------------------------------------------------")

    doc.close()
    return chunk_text  # sera passado para a stage_b


# ─────────────────────────────────────────────
#  Metricas QA
# ─────────────────────────────────────────────


def compute_cer_n(gt_text: str, extracted_text: str) -> float:
    """
    CER normalizado: edit distance em nivel de caractere / len(gt).
    Normaliza antes (sem acentos, lowercase, sem espacos duplos)
    para nao penalizar diferencas triviais de encoding entre digital e OCR.
    Retorna valor em [0.0, 1.0] — quanto menor, melhor.
    """

    def normalize(t: str) -> str:
        t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii")
        return " ".join(t.lower().split())

    a = normalize(gt_text)
    b = normalize(extracted_text)

    # Wagner-Fischer (edit distance em O(n*m))
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[j] = prev[j - 1]
            else:
                dp[j] = 1 + min(prev[j], dp[j - 1], prev[j - 1])

    edit_dist = dp[n]
    return round(edit_dist / max(len(a), 1), 4)


# ─────────────────────────────────────────────
#  ETAPA B — Blind Draw
# ─────────────────────────────────────────────


def stage_b(pdf_path: str, label: str, chunk_text: str) -> dict:
    path = Path(pdf_path)
    output_path = path.with_name(f"{path.stem}_bbox{path.suffix}")

    print(f"\n  {'-'*56}")
    print(f"  Documento {label}: {path.name}")
    print(f"  {'-'*56}")

    doc = fitz.open(str(path))
    page = doc[0]

    # if/else simples — sem logica adicional
    mode = detect_mode(page)
    print(f"  Modo detectado : {mode.upper()}")

    t_start = time.perf_counter()  # inicia medicao de tempo

    if mode == "digital":
        # Busca direta: PyMuPDF localiza o chunk no texto nativo
        extracted_text = page.get_text("text").strip()
        hits = page.search_for(chunk_text)
    else:
        # OCR: busca palavra por palavra com limiar de 70%
        print("    -> Rasterizando pagina e chamando Tesseract...")
        tp = page.get_textpage_ocr(language=OCR_LANGUAGE, dpi=OCR_DPI, full=True)
        extracted_text = page.get_text("text", textpage=tp).strip()

        words = [w for w in chunk_text.split() if len(w) >= 3]  # ignora tokens curtos
        min_hits = int(len(words) * 0.7)  # 70% das palavras precisam ser encontradas
        hits = []
        found = 0
        for word in words:
            rects = page.search_for(word, textpage=tp)
            if rects:
                hits.extend(rects)
                found += 1
        print(
            f"    -> Palavras buscadas: {len(words)} | encontradas: {found} | minimo: {min_hits}"
        )
        if found < min_hits:
            print("    -> AVISO: menos de 70% das palavras encontradas.")
            hits = []

    elapsed = time.perf_counter() - t_start  # fim medicao de tempo

    print(f"  Hits encontrados: {len(hits)}")

    chunk_bbox = compute_union_bbox(hits)
    print(f"  Chunk bbox      : {chunk_bbox}")

    if chunk_bbox:
        draw_bbox(page, chunk_bbox, mode)
    else:
        print("  AVISO: nenhuma regiao encontrada — bbox nao desenhada.")

    doc.save(str(output_path))
    doc.close()
    print(f"  Salvo           : {output_path.name}")

    cer_n = compute_cer_n(chunk_text, extracted_text)
    print(f"  CER_n           : {cer_n:.4f}")
    print(f"  Tempo (s)       : {elapsed:.3f}s")

    return {
        "label": label,
        "mode": mode,
        "cer_n": cer_n,
        "elapsed_s": round(elapsed, 3),
    }


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        print(
            "Uso: python pymupdf_tesseract_smoke_test.py "
            "ground_truth.pdf pdf_a.pdf pdf_b.pdf"
        )
        sys.exit(1)

    gt_path, pdf_a, pdf_b = sys.argv[1], sys.argv[2], sys.argv[3]

    # Etapa A — extrai o chunk
    chunk_text = stage_a(gt_path)

    # Etapa B — localiza e desenha, ordem aleatoria
    print(f"\n{'='*60}")
    print("  ETAPA B - Blind Draw")
    print(f"{'='*60}")

    candidates = [("A", pdf_a), ("B", pdf_b)]
    random.shuffle(candidates)
    print(f"\n  Ordem: {' -> '.join(l for l, _ in candidates)}")

    results = []
    for label, path in candidates:
        results.append(stage_b(path, label, chunk_text))

    # Tabela de metricas QA
    print(f"\n{'='*60}")
    print("  QA METRICS")
    print(f"{'='*60}")
    print(f"  {'Doc':<6} {'Modo':<10} {'CER_n':>8} {'Tempo (s)':>10}")
    print(f"  {'-'*38}")
    for r in results:
        print(
            f"  {r['label']:<6} {r['mode']:<10} {r['cer_n']:>8.4f} {r['elapsed_s']:>10.3f}s"
        )
    print(f"{'='*60}\n")


if __name__ == "__main__":
    # python smoke_test.py pdf/ground_truth.pdf pdf/table_digital.pdf pdf/table_img.pdf
    main()
