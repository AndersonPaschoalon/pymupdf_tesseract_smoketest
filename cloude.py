"""
PyMuPDF + Tesseract — Smoke Test (Two-Stage)
=============================================

Experimento em duas etapas para testar a adaptabilidade da integração
PyMuPDF + Tesseract em documentos de origem mista, sem machine learning.

ETAPA A — Extração do Ground Truth
  Recebe um PDF puramente digital (single page, tabela).
  Extrai UM ÚNICO CHUNK representando toda a página, capturando:
    • texto completo
    • bounding box de cobertura normalizada (0..1 relativo à página)

ETAPA B — Blind Draw
  Recebe PDF-A e PDF-B em ordem ALEATÓRIA.
  Para cada documento, de forma completamente agnóstica:
    1. Detecta automaticamente se é texto digital ou imagem (→ Tesseract)
    2. Extrai blocos com suas bboxes
    3. Localiza os blocos que melhor correspondem ao chunk do Ground Truth
       via fuzzy matching (difflib.SequenceMatcher) — tolerante a erros de OCR
    4. Desenha a bounding box sobre a região encontrada
    5. Salva <nome>_bbox.pdf

Uso:
    python pymupdf_tesseract_smoke_test.py ground_truth.pdf pdf_a.pdf pdf_b.pdf

Saída:
    pdf_a_bbox.pdf  (e/ou nome original + _bbox)
    pdf_b_bbox.pdf
    Relatório no stdout com modo detectado, score de match e bbox final.
"""

import difflib
import random
import sys
import unicodedata
from pathlib import Path

import fitz  # PyMuPDF

# ─────────────────────────────────────────────────────────────────────────────
#  Configurações
# ─────────────────────────────────────────────────────────────────────────────

OCR_LANGUAGE = "por+eng"  # idiomas Tesseract
OCR_DPI = 300  # DPI de rasterização para OCR
DIGITAL_THRESHOLD = 20  # chars mínimos para considerar "texto digital"
FUZZY_BLOCK_CUTOFF = 0.35  # score mínimo para incluir bloco no match
BBOX_PADDING = 4  # pontos de margem ao redor da bbox final

# Estilo visual
COLOR_DIGITAL = (0.1, 0.5, 0.9)  # azul  — caminho digital
COLOR_OCR = (0.9, 0.3, 0.1)  # laranja — caminho OCR
BBOX_WIDTH = 2.5
FILL_OPACITY = 0.10


# ─────────────────────────────────────────────────────────────────────────────
#  Utilitários
# ─────────────────────────────────────────────────────────────────────────────


def normalize_text(text: str) -> str:
    """
    Normaliza texto para comparação fuzzy:
    remove acentos, lowercase, colapsa espaços.
    Reduz o impacto de erros típicos de OCR.
    """
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_text = nfkd.encode("ascii", "ignore").decode("ascii")
    return " ".join(ascii_text.lower().split())


def fuzzy_score(a: str, b: str) -> float:
    """SequenceMatcher ratio entre duas strings normalizadas."""
    return difflib.SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def pad_rect(rect: fitz.Rect, padding: float, page_rect: fitz.Rect) -> fitz.Rect:
    """Expande bbox por `padding` pontos, respeitando os limites da página."""
    return fitz.Rect(
        max(rect.x0 - padding, page_rect.x0),
        max(rect.y0 - padding, page_rect.y0),
        min(rect.x1 + padding, page_rect.x1),
        min(rect.y1 + padding, page_rect.y1),
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Detecção de modo
# ─────────────────────────────────────────────────────────────────────────────


def detect_mode(page: fitz.Page) -> str:
    """
    Retorna "digital" se a página contém texto nativo extraível,
    ou "ocr" se o conteúdo é imagem (Tesseract necessário).

    IMPORTANTE: esta lógica é responsabilidade do desenvolvedor —
    a integração PyMuPDF+Tesseract não faz essa detecção automaticamente.
    """
    raw = page.get_text("text").strip()
    return "digital" if len(raw) >= DIGITAL_THRESHOLD else "ocr"


# ─────────────────────────────────────────────────────────────────────────────
#  Extração de blocos
# ─────────────────────────────────────────────────────────────────────────────


def extract_blocks(page: fitz.Page, mode: str) -> list[dict]:
    """
    Extrai lista de blocos [{text, bbox}] usando o caminho adequado:
      - digital : PyMuPDF nativo (get_text "blocks")
      - ocr     : PyMuPDF -> Tesseract (get_textpage_ocr)

    Em ambos os casos a interface downstream é idêntica.
    """
    if mode == "digital":
        raw_blocks = page.get_text("blocks")
    else:
        print("      -> Rasterizando e chamando Tesseract...")
        tp = page.get_textpage_ocr(language=OCR_LANGUAGE, dpi=OCR_DPI, full=True)
        raw_blocks = page.get_text("blocks", textpage=tp)

    blocks = []
    for b in raw_blocks:
        x0, y0, x1, y1, text, *_ = b
        text = text.strip()
        if text:
            blocks.append({"bbox": fitz.Rect(x0, y0, x1, y1), "text": text})
    return blocks


# ─────────────────────────────────────────────────────────────────────────────
#  ETAPA A — Ground Truth
# ─────────────────────────────────────────────────────────────────────────────


def stage_a_extract_ground_truth(gt_path: str) -> dict:
    """
    Etapa A: extrai o chunk unico do PDF de ground truth (texto digital).

    Retorna:
        {
          "text"      : str   — texto completo da pagina,
          "bbox_norm" : tuple — (x0,y0,x1,y1) normalizado [0..1] relativo a pagina,
          "page_size" : tuple — (width, height) em pontos,
        }
    """
    print(f"\n{'='*60}")
    print("  ETAPA A - Ground Truth")
    print(f"  Arquivo: {Path(gt_path).name}")
    print(f"{'='*60}")

    doc = fitz.open(gt_path)
    page = doc[0]
    pw, ph = page.rect.width, page.rect.height

    mode = detect_mode(page)
    if mode != "digital":
        print("  AVISO: Ground truth nao parece ser texto digital puro.")
        print("         Continuando com extracao nativa (pode estar incompleto).")

    blocks = extract_blocks(page, "digital")  # GT e sempre digital por definicao

    if not blocks:
        doc.close()
        raise ValueError("Nenhum bloco extraido do ground truth.")

    # Chunk unico = union de todas as bboxes
    union = blocks[0]["bbox"]
    for b in blocks[1:]:
        union = union | b["bbox"]

    full_text = "\n".join(b["text"] for b in blocks)

    # Normaliza bbox para [0..1] — permite comparar com paginas de tamanho diferente
    bbox_norm = (union.x0 / pw, union.y0 / ph, union.x1 / pw, union.y1 / ph)

    print(f"  Blocos extraidos : {len(blocks)}")
    print(f"  Bbox (abs)       : {union}")
    print(f"  Bbox (norm)      : {tuple(f'{v:.4f}' for v in bbox_norm)}")
    print(f"  Chars no chunk   : {len(full_text)}")
    print(f"\n  -- Texto do chunk -------------------------------------------")
    print(full_text[:600] + ("..." if len(full_text) > 600 else ""))
    print(f"  -------------------------------------------------------------")

    doc.close()
    return {"text": full_text, "bbox_norm": bbox_norm, "page_size": (pw, ph)}


# ─────────────────────────────────────────────────────────────────────────────
#  ETAPA B — Blind Draw
# ─────────────────────────────────────────────────────────────────────────────


def match_blocks_to_chunk(blocks: list[dict], gt_chunk: dict) -> list[dict]:
    """
    Encontra os blocos que melhor correspondem ao texto do ground truth.

    Estrategia:
      1. Score global: cada bloco e comparado contra o texto completo do GT
         (nao apenas contra si mesmo) — evita falsos negativos em blocos curtos
         onde o score isolado seria baixo.
      2. Score local: bloco vs. trecho proporcional do GT (fallback).
         Usa o maior dos dois.
      3. Inclui blocos com score >= FUZZY_BLOCK_CUTOFF.
    """
    gt_text = gt_chunk["text"]
    gt_norm = normalize_text(gt_text)
    matched = []

    for block in blocks:
        b_norm = normalize_text(block["text"])
        if not b_norm:
            continue

        # Score 1: substring direta — o texto do bloco aparece no GT?
        # Usa uma janela do GT de tamanho proporcional ao bloco para evitar
        # penalizacao por diferenca de comprimento (problema central do SequenceMatcher
        # ao comparar textos de tamanhos muito diferentes).
        window = gt_norm[: max(len(b_norm) * 3, 120)]
        score_window = difflib.SequenceMatcher(None, b_norm, window).ratio()

        # Score 2: busca o melhor alinhamento local do bloco dentro do GT
        # Divide o GT em segmentos do tamanho do bloco e pega o melhor score
        seg_len = max(len(b_norm), 20)
        best_local = 0.0
        for start in range(0, max(1, len(gt_norm) - seg_len + 1), max(1, seg_len // 2)):
            segment = gt_norm[start : start + seg_len]
            s = difflib.SequenceMatcher(None, b_norm, segment).ratio()
            if s > best_local:
                best_local = s

        best_score = max(score_window, best_local)

        if best_score >= FUZZY_BLOCK_CUTOFF:
            matched.append({**block, "score": best_score})

    # Fallback: se nada passou do threshold, pega os top-3 por score
    if not matched and blocks:
        scored = sorted(
            [{**b, "score": fuzzy_score(b["text"], gt_text)} for b in blocks],
            key=lambda x: x["score"],
            reverse=True,
        )
        matched = scored[:3]
        print("      AVISO: Threshold nao atingido — usando fallback (top-3 blocos).")

    return matched


def stage_b_blind_draw(pdf_path: str, label: str, gt_chunk: dict) -> None:
    """
    Etapa B: processa um documento de forma cega (sem saber se e digital ou imagem),
    localiza o chunk do GT via fuzzy matching e desenha a bbox.
    """
    path = Path(pdf_path)
    output_path = path.with_name(f"{path.stem}_bbox{path.suffix}")

    print(f"\n  {'-'*56}")
    print(f"  Documento {label}: {path.name}")
    print(f"  {'-'*56}")

    doc = fitz.open(str(path))
    page = doc[0]

    # ── Deteccao automatica (agnostica) ──────────────────────
    mode = detect_mode(page)
    color = COLOR_DIGITAL if mode == "digital" else COLOR_OCR
    print(f"  Modo detectado   : {mode.upper()}")

    # ── Extracao de blocos pelo caminho adequado ──────────────
    blocks = extract_blocks(page, mode)
    print(f"  Blocos extraidos : {len(blocks)}")

    if not blocks:
        print("  ERRO: Nenhum bloco encontrado — abortando este documento.")
        doc.close()
        return

    # ── Fuzzy matching contra o ground truth ─────────────────
    matched = match_blocks_to_chunk(blocks, gt_chunk)
    scores_str = [f"{m['score']:.2f}" for m in matched]
    avg_score = sum(m["score"] for m in matched) / len(matched)
    print(f"  Blocos matched   : {len(matched)}  (scores: {scores_str})")

    # ── Union bbox dos blocos matched ─────────────────────────
    chunk_bbox = matched[0]["bbox"]
    for m in matched[1:]:
        chunk_bbox = chunk_bbox | m["bbox"]
    chunk_bbox = pad_rect(chunk_bbox, BBOX_PADDING, page.rect)
    print(f"  Chunk bbox final : {chunk_bbox}")

    # ── Desenho ───────────────────────────────────────────────
    # Highlight semitransparente
    page.draw_rect(
        chunk_bbox, color=color, fill=color, fill_opacity=FILL_OPACITY, width=0
    )
    # Borda colorida (azul=digital, laranja=OCR)
    page.draw_rect(chunk_bbox, color=color, width=BBOX_WIDTH)

    # Legenda
    label_text = (
        f"[{label}] modo: {mode.upper()} | "
        f"match: {len(matched)} blocos | "
        f"score avg: {avg_score:.2f}"
    )
    fs = max(6, min(9, chunk_bbox.width / 35))
    page.insert_text(
        fitz.Point(chunk_bbox.x0 + 3, chunk_bbox.y0 + fs + 3),
        label_text,
        fontsize=fs,
        color=color,
        fontname="helv",
    )

    doc.save(str(output_path))
    doc.close()
    print(f"  Salvo            : {output_path.name}")


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        print(
            "Uso: python pymupdf_tesseract_smoke_test.py "
            "ground_truth.pdf pdf_a.pdf pdf_b.pdf"
        )
        sys.exit(1)

    gt_path, pdf_a, pdf_b = sys.argv[1], sys.argv[2], sys.argv[3]

    # ── ETAPA A ──────────────────────────────────────────────
    gt_chunk = stage_a_extract_ground_truth(gt_path)

    # ── ETAPA B — ordem aleatoria (blind) ────────────────────
    print(f"\n{'='*60}")
    print("  ETAPA B - Blind Draw")
    print(f"{'='*60}")

    candidates = [("A", pdf_a), ("B", pdf_b)]
    random.shuffle(candidates)
    order = " -> ".join(label for label, _ in candidates)
    print(f"\n  Ordem de processamento (aleatorio): {order}")

    for label, path in candidates:
        stage_b_blind_draw(path, label, gt_chunk)

    print(f"\n{'='*60}")
    print("  Smoke test concluido.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
