"""Финализация отчёта: обновление полей Word (оглавление, номера страниц)
через COM-автоматизацию Word, экспорт в PDF и рендер страниц для проверки.

Запуск: python finalize_report.py [путь_к_docx]
"""
from __future__ import annotations

import sys
from pathlib import Path

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def _rebuild_equations(doc) -> int:
    """Пересобрать OMath через Word BuildUp — убирает «пустые квадратики»."""
    n = int(doc.OMaths.Count)
    if n == 0:
        return 0
    try:
        doc.OMaths.BuildUp()
    except Exception as exc:  # noqa: BLE001
        print(f"Предупреждение OMaths.BuildUp: {exc}")
        for i in range(1, n + 1):
            try:
                doc.OMaths(i).BuildUp()
            except Exception:
                pass
    return n


def _format_toc(doc) -> int:
    """Оглавление: слева, без растяжки слов, отточие до номера страницы."""
    names = {
        "TOC 1", "TOC 2", "TOC 3",
        "Оглавление 1", "Оглавление 2", "Оглавление 3",
        "toc 1", "toc 2",
    }
    n = 0
    # ширина текста 16,5 см ≈ 467,7 pt
    tab_pos = 467.7
    for i in range(1, doc.Paragraphs.Count + 1):
        p = doc.Paragraphs(i)
        try:
            st = str(p.Style.NameLocal)
        except Exception:
            continue
        if st not in names and not st.lower().startswith("toc") \
                and not st.lower().startswith("оглавление"):
            continue
        p.Alignment = 0  # wdAlignParagraphLeft
        p.Format.FirstLineIndent = 0
        p.Format.SpaceBefore = 0
        p.Format.SpaceAfter = 0
        p.Format.LineSpacingRule = 1  # wdLineSpace1pt5
        if st.endswith("2") or st.endswith("3"):
            p.Format.LeftIndent = 21.3
        else:
            p.Format.LeftIndent = 0
        p.Range.Font.Name = "Times New Roman"
        p.Range.Font.Size = 14
        p.Range.Font.Color = 0
        p.Range.Font.Bold = False
        try:
            p.TabStops.ClearAll()
            # Alignment 2 = right, Leader 1 = dots
            p.TabStops.Add(Position=tab_pos, Alignment=2, Leader=1)
        except Exception:
            pass
        n += 1
    return n


def shrink_naries(docx_path: Path) -> int:
    """После BuildUp Word снова увеличивает знаки суммы — вернуть обычный размер."""
    import docx
    from lxml import etree

    document = docx.Document(str(docx_path))
    n = 0
    tag_pr = f"{{{M_NS}}}naryPr"
    tag_grow = f"{{{M_NS}}}grow"
    val_attr = f"{{{M_NS}}}val"
    for nary_pr in document.element.iter(tag_pr):
        grow = nary_pr.find(tag_grow)
        if grow is None:
            grow = etree.SubElement(nary_pr, tag_grow)
        grow.set(val_attr, "0")
        n += 1
    document.save(str(docx_path))
    return n


def update_fields(docx_path: Path) -> None:
    import win32com.client  # noqa: F401  (pywin32)
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(docx_path), ReadOnly=False)
        n_eq = _rebuild_equations(doc)
        print(f"Формул OMath пересобрано: {n_eq}")
        for i in range(doc.Fields.Count):
            doc.Fields(i + 1).Update()
        for toc in doc.TablesOfContents:
            toc.Update()
        n_toc = _format_toc(doc)
        print(f"Строк оглавления оформлено: {n_toc}")
        doc.Save()
        doc.Close(False)
    finally:
        word.Quit()

    n_nary = shrink_naries(docx_path)
    print(f"Знаков суммы с обычным размером: {n_nary}")

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(docx_path), ReadOnly=False)
        pdf_path = docx_path.with_suffix(".pdf")
        doc.ExportAsFixedFormat(str(pdf_path), 17)  # 17 = wdExportFormatPDF
        doc.Close(False)
        print(f"Поля обновлены, PDF: {pdf_path}")
    finally:
        word.Quit()


def render_pages(pdf_path: Path, out_dir: Path, dpi: int = 110) -> list[Path]:
    import fitz  # PyMuPDF
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("page_*.png"):
        old.unlink()
    doc = fitz.open(str(pdf_path))
    pages = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=dpi)
        p = out_dir / f"page_{i + 1:02d}.png"
        pix.save(str(p))
        pages.append(p)
    print(f"Отрендерено страниц: {len(pages)} -> {out_dir}")
    return pages


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("используйте: python finalize_report.py <путь к docx>")
        sys.exit(1)
    docx_path = Path(sys.argv[1])
    update_fields(docx_path)
    render_pages(docx_path.with_suffix(".pdf"),
                 docx_path.parent / "report_pages")
