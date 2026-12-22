"""Сборка отчёта по курсовой работе в формате Word (docx).

Оформление по методическим указаниям ВГУ (ПММ): Times New Roman 14,
интервал 1,5, отступ 1,25 см, поля 30/15/20/20 мм; подписи «Рис. N. …»,
«Таблица N. …» (таблица — справа); формулы — отдельно, с индексами.

Запуск: python make_report.py [путь_к_титулу] [путь_к_отчёту]
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import docx
import latex2mathml.converter
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree

CODE_DIR = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))
import config  # noqa: E402

# Среднее тире (по ГОСТ / методичке), не длинное —
EN_DASH = "\u2013"
MML2OMML_XSL = Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL")

TOPIC = ("Классификация микроскопических изображений грибковых инфекций "
         "методами глубокого обучения")

FIGS = config.REPORTS_DIR
CURVES = FIGS / "curves"
TITLE_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path(r"C:\Users\vladi\Downloads\титул курсовая.docx")
OUT_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else \
    config.PROJECT / "Отчет_Классификация_микроскопических_изображений_грибков.docx"


# ------------------------------------------------------------- загрузка ---
def load_results() -> dict:
    res = {}
    with open(FIGS / "comparison.json", encoding="utf-8") as f:
        res["cmp"] = json.load(f)
    with open(FIGS / "eda" / "eda_summary.json", encoding="utf-8") as f:
        res["eda"] = json.load(f)
    for name in ("baseline", "efficientnet", "dinov2"):
        with open(FIGS / f"history_{name}.json", encoding="utf-8") as f:
            res[f"hist_{name}"] = json.load(f)
    import pandas as pd
    res["robust"] = pd.read_csv(FIGS / "robustness.csv")
    res["per_class"] = pd.read_csv(FIGS / "per_class.csv")
    res["splits"] = pd.read_csv(config.SPLITS_CSV)
    return res


R = load_results()
CMP = R["cmp"]


def fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def train_time(name: str) -> str:
    tot = sum(h.get("epoch_time_s", 0) for h in R[f"hist_{name}"])
    return f"{tot / 60:.0f}"


# ------------------------------------------------------------ оформление ---
def apply_style(st, *, font: str = "Times New Roman",
                size: int = 14, bold: bool | None = None, italic: bool | None = None,
                align=None, first_indent: Cm | None = None, left_indent: Cm | None = None,
                line: float = 1.5, before: int = 0, after: int = 0,
                page_break: bool = False, keep_next: bool = False):
    st.font.name = font
    st.font.size = Pt(size)
    if bold is not None:
        st.font.bold = bold
    if italic is not None:
        st.font.italic = italic
    st.font.color.rgb = RGBColor(0, 0, 0)
    rpr = st.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), font)
    rfonts.set(qn("w:cs"), font)
    pf = st.paragraph_format
    if align is not None:
        pf.alignment = align
    if first_indent is not None:
        pf.first_line_indent = first_indent
    if left_indent is not None:
        pf.left_indent = left_indent
    pf.line_spacing = line
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.page_break_before = page_break
    pf.keep_with_next = keep_next
    return st


def set_style(doc: docx.Document, name: str, **kw):
    return apply_style(doc.styles[name], **kw)


def ensure_builtin(doc: docx.Document, name: str,
                   stype: WD_STYLE_TYPE):
    try:
        return doc.styles[name]
    except KeyError:
        return doc.styles.add_style(name, stype, builtin=True)


def ensure_para_style(doc: docx.Document, name: str):
    try:
        return doc.styles[name]
    except KeyError:
        return doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)


def setup_styles(doc: docx.Document) -> None:
    set_style(doc, "Normal", align=WD_ALIGN_PARAGRAPH.JUSTIFY,
              first_indent=Cm(1.25), line=1.5)
    ensure_builtin(doc, "Heading 1", WD_STYLE_TYPE.PARAGRAPH)
    ensure_builtin(doc, "Heading 2", WD_STYLE_TYPE.PARAGRAPH)
    for name, lvl in (("Heading 1", 0), ("Heading 2", 1)):
        st = doc.styles[name]
        ppr = st.element.get_or_add_pPr()
        ol = OxmlElement("w:outlineLvl")
        ol.set(qn("w:val"), str(lvl))
        ppr.append(ol)
    # разделы с новой страницы; интервал после заголовка 7–10 мм (~12–18 пт)
    # keep_next=False: иначе Word оставляет пустые страницы перед крупными рисунками
    set_style(doc, "Heading 1", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
              first_indent=Cm(0), line=1.5, before=0, after=18,
              page_break=True, keep_next=False)
    set_style(doc, "Heading 2", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
              first_indent=Cm(0), line=1.5, before=12, after=12, keep_next=True)

    st = ensure_para_style(doc, "РисПодпись")
    apply_style(st, align=WD_ALIGN_PARAGRAPH.CENTER,
                first_indent=Cm(0), line=1.0, before=6, after=10)
    st = ensure_para_style(doc, "ТаблПодпись")
    apply_style(st, align=WD_ALIGN_PARAGRAPH.RIGHT,
                first_indent=Cm(0), line=1.0, before=10, after=4)
    st = ensure_para_style(doc, "Источник")
    apply_style(st, align=WD_ALIGN_PARAGRAPH.LEFT,
                first_indent=Cm(0), line=1.5)
    st = ensure_para_style(doc, "Код")
    apply_style(st, font="Consolas", size=9,
                align=WD_ALIGN_PARAGRAPH.LEFT, first_indent=Cm(0),
                line=1.0, before=0, after=0)
    st = ensure_para_style(doc, "СписокТире")
    apply_style(st, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                first_indent=Cm(1.25), line=1.5)

    # оглавление: без абзацного отступа и без выравнивания по ширине,
    # иначе Word растягивает строки и переносит отточие на отдельную строку
    usable = Cm(16.5)
    for name, left in (("TOC 1", Cm(0)), ("TOC 2", Cm(0.75)),
                       ("Оглавление 1", Cm(0)), ("Оглавление 2", Cm(0.75))):
        st = ensure_para_style(doc, name)
        apply_style(st, align=WD_ALIGN_PARAGRAPH.LEFT,
                    first_indent=Cm(0), left_indent=left, line=1.5,
                    before=0, after=0)
        try:
            st.paragraph_format.tab_stops.add_tab_stop(
                usable, WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        except Exception:
            pass


class Counters:
    fig = 0
    tab = 0
    frm = 0  # всего формул (для итога)
    frm_sec: dict[int, int] = {}  # номер внутри раздела (методичка: 3.1, 3.2, …)


def h1(doc, text):
    doc.add_paragraph(_fix_dashes(text), style="Heading 1")


def h2(doc, text):
    doc.add_paragraph(_fix_dashes(text), style="Heading 2")


def _fix_dashes(text: str) -> str:
    """Длинное тире (—) → среднее (–) по требованию оформления."""
    return text.replace("\u2014", EN_DASH)


def para(doc, text):
    doc.add_paragraph(_fix_dashes(text), style="Normal")


def para_mix(doc, parts):
    """Абзац с фрагментами текста и встроенными формулами Word (OMML)."""
    p = doc.add_paragraph(style="Normal")
    for part in parts:
        if isinstance(part, tuple) and part[0] == "m":
            p._p.append(_latex_to_omml_element(part[1]))
        else:
            run = p.add_run(_fix_dashes(str(part)))
            run.font.name = "Times New Roman"
            run.font.size = Pt(14)
            run.font.color.rgb = RGBColor(0, 0, 0)
            rpr = run._element.get_or_add_rPr()
            rfonts = rpr.get_or_add_rFonts()
            rfonts.set(qn("w:eastAsia"), "Times New Roman")
    return p


def bullets(doc, items):
    for it in items:
        doc.add_paragraph(EN_DASH + " " + _fix_dashes(it), style="СписокТире")


def figure(doc, path: Path, caption: str, width_cm: float = 14.0):
    """Подпись по методичке: «Рис. N. Название» под иллюстрацией."""
    Counters.fig += 1
    num = Counters.fig
    p = doc.add_paragraph(style="РисПодпись")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.widow_control = True
    p.paragraph_format.keep_together = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph(
        _fix_dashes(f"Рис. {num}. {caption}"), style="РисПодпись")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.keep_with_next = False
    cap.paragraph_format.space_before = Pt(4)
    cap.paragraph_format.space_after = Pt(8)
    cap.paragraph_format.widow_control = True
    cap.paragraph_format.keep_together = True


def _grid_borders(t) -> None:
    tbl_pr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tbl_pr.append(borders)


def table(doc, header: list[str], rows: list[list[str]], caption: str,
          font_size: int = 12, keep_together: bool = False):
    """Подпись по методичке: справа «Таблица N. Название»."""
    Counters.tab += 1
    cap = doc.add_paragraph(
        _fix_dashes(f"Таблица {Counters.tab}. {caption}"),
        style="ТаблПодпись")
    cap.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    cap.paragraph_format.keep_with_next = True
    cap.paragraph_format.keep_together = True
    t = doc.add_table(rows=len(rows) + 1, cols=len(header))
    try:
        t.style = doc.styles["Table Grid"]
    except KeyError:
        _grid_borders(t)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    data = [header] + rows
    for i, row in enumerate(data):
        tr = t.rows[i]._tr
        tr_pr = tr.get_or_add_trPr()
        if i == 0:
            hdr = OxmlElement("w:tblHeader")
            tr_pr.append(hdr)
        if keep_together:
            cant = OxmlElement("w:cantSplit")
            tr_pr.append(cant)
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            cp = cell.paragraphs[0]
            cp.paragraph_format.first_line_indent = Cm(0)
            cp.paragraph_format.line_spacing = 1.0
            if keep_together and i < len(data) - 1:
                cp.paragraph_format.keep_with_next = True
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 or j > 0 \
                else WD_ALIGN_PARAGRAPH.LEFT
            run = cp.add_run(_fix_dashes(str(val)))
            run.font.name = "Times New Roman"
            run.font.size = Pt(font_size)
            if i == 0:
                run.font.bold = True
    # одна пустая строка после таблицы
    sp = doc.add_paragraph(style="Normal")
    sp.paragraph_format.first_line_indent = Cm(0)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(0)


def _clean_omml(root: etree._Element) -> etree._Element:
    """Убрать лишние xmlns, проставить xml:space на m:t — иначе в Word бывают □."""
    M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    for el in root.iter():
        # оставить только m: / w: атрибуты
        for attr in list(el.attrib):
            if attr.startswith("{") and not (
                attr.startswith(f"{{{M}}}") or attr.startswith(f"{{{W}}}")
                or attr.startswith("{http://www.w3.org/XML/1998/namespace}")
            ):
                del el.attrib[attr]
        if el.tag == f"{{{M}}}t":
            el.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            if el.text is None:
                el.text = ""
    # не раздувать знаки суммы/интеграла до высоты операнда
    for nary_pr in root.iter(f"{{{M}}}naryPr"):
        grow = nary_pr.find(f"{{{M}}}grow")
        if grow is None:
            grow = etree.SubElement(nary_pr, f"{{{M}}}grow")
        grow.set(f"{{{M}}}val", "0")
    # сбросить чужие default-namespaces на корне
    etree.cleanup_namespaces(root)
    return root


@lru_cache(maxsize=64)
def _latex_to_omml_xml(latex: str) -> str:
    """LaTeX → MathML → OMML (нативное уравнение Microsoft Word)."""
    mathml = latex2mathml.converter.convert(latex)
    tree = etree.fromstring(mathml.encode("utf-8"))
    transform = etree.XSLT(etree.parse(str(MML2OMML_XSL)))
    omml_tree = transform(tree)
    root = omml_tree.getroot()
    root = _clean_omml(root)
    # только m:oMath (inline) — без oMathPara, иначе ломается выравнивание с табами
    if root.tag.endswith("oMathPara"):
        inner = root.find("{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath")
        if inner is not None:
            root = inner
    xml = etree.tostring(root, encoding="unicode")
    # гарантируем объявление xmlns:m на корне
    if 'xmlns:m=' not in xml:
        xml = xml.replace(
            "<m:oMath",
            '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"',
            1,
        )
    return xml


def _latex_to_omml_element(latex: str):
    return parse_xml(_latex_to_omml_xml(latex))


def _set_cell_widths(row, widths_cm: list[float]) -> None:
    for cell, w in zip(row.cells, widths_cm):
        cell.width = Cm(w)


def _clear_table_borders(table) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        el.set(qn("w:sz"), "0")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "auto")
        borders.append(el)
    # заменить старые границы, если есть
    old = tbl_pr.find(qn("w:tblBorders"))
    if old is not None:
        tbl_pr.remove(old)
    tbl_pr.append(borders)


def formula(doc, latex: str, section: int):
    """Формула по центру, номер (N.M) справа — безрамочная 3-колоночная таблица."""
    if not MML2OMML_XSL.exists():
        raise FileNotFoundError(f"Не найден MML2OMML.XSL: {MML2OMML_XSL}")
    Counters.frm += 1
    Counters.frm_sec[section] = Counters.frm_sec.get(section, 0) + 1
    num = f"{section}.{Counters.frm_sec[section]}"

    # слева/справа одинаковая ширина → формула визуально по центру страницы
    widths = [2.0, 12.5, 2.0]
    table = doc.add_table(rows=1, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _clear_table_borders(table)
    _set_cell_widths(table.rows[0], widths)
    left, mid, right = table.rows[0].cells

    for cell in (left, mid, right):
        cell.text = ""
        cp = cell.paragraphs[0]
        cp.paragraph_format.first_line_indent = Cm(0)
        cp.paragraph_format.space_before = Pt(2)
        cp.paragraph_format.space_after = Pt(2)
        cp.paragraph_format.line_spacing = 1.0

    mid.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    mid.paragraphs[0]._p.append(_latex_to_omml_element(latex))

    right.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = right.paragraphs[0].add_run(f"({num})")
    run.font.name = "Times New Roman"
    run.font.size = Pt(14)

    # пустая строка после формулы
    sp = doc.add_paragraph(style="Normal")
    sp.paragraph_format.first_line_indent = Cm(0)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(0)


def src_items(doc, items: list[str]):
    """Список источников по методичке: Times 14, 1,5; висячий отступ 1,25 см."""
    for i, it in enumerate(items, 1):
        text = (it.replace("\u2014", EN_DASH).replace(" - ", f" {EN_DASH} ")
                .replace("[и др.]", "[и\u00A0др.]"))
        p = doc.add_paragraph(style="Источник")
        pf = p.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.left_indent = Cm(1.5)
        pf.first_line_indent = Cm(-1.5)
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.5
        r = p.add_run(f"{i}. {text}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)
        r.font.color.rgb = RGBColor(0, 0, 0)


def toc_field(doc):
    ttl = doc.add_paragraph(style="Normal")
    ttl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ttl.paragraph_format.first_line_indent = Cm(0)
    ttl.paragraph_format.page_break_before = True
    ttl.paragraph_format.space_after = Pt(18)
    r = ttl.add_run("СОДЕРЖАНИЕ")
    r.font.bold = True
    try:
        p = doc.add_paragraph(style="TOC 1")
    except KeyError:
        p = doc.add_paragraph(style="Normal")
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.left_indent = Cm(0)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run()
    fld_b = OxmlElement("w:fldChar"); fld_b.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve")
    instr.text = r'TOC \o "1-2" \h \z \u'
    fld_s = OxmlElement("w:fldChar"); fld_s.set(qn("w:fldCharType"), "separate")
    r._r.append(fld_b); r._r.append(instr); r._r.append(fld_s)
    r2 = p.add_run("(оглавление)")
    fld_e = OxmlElement("w:fldChar"); fld_e.set(qn("w:fldCharType"), "end")
    r2._r.append(fld_e)


def setup_header(doc):
    sec = doc.sections[0]
    sec.different_first_page_header_footer = True
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(1.5)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hp.paragraph_format.first_line_indent = Cm(0)
    hp.paragraph_format.line_spacing = 1.0
    r = hp.add_run()
    fld_b = OxmlElement("w:fldChar"); fld_b.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.text = "PAGE"
    fld_e = OxmlElement("w:fldChar"); fld_e.set(qn("w:fldCharType"), "end")
    r._r.append(fld_b); r._r.append(instr); r._r.append(fld_e)
    r.font.name = "Times New Roman"; r.font.size = Pt(12)


def add_model_curves(doc, model_key: str, name_ru: str) -> None:
    """Три рисунка: loss, accuracy, macro-F1 (train и val)."""
    figure(doc, CURVES / f"{model_key}_loss.png",
           f"Кривые функции потерь (train / val) модели {name_ru}", 12.5)
    figure(doc, CURVES / f"{model_key}_acc.png",
           f"Кривые точности (train / val) модели {name_ru}", 12.5)
    figure(doc, CURVES / f"{model_key}_macro_f1.png",
           f"Кривые macro-F1 (train / val) модели {name_ru}", 12.5)


# ------------------------------------------------------------ содержание ---
def add_intro(doc):
    h1(doc, "ВВЕДЕНИЕ")
    para(doc, "Микромицеты (плесневые и дерматофитные грибы) являются одной из "
              "наиболее частых причин поверхностных инфекций кожи и её придатков. "
              "«Золотым стандартом» лабораторной диагностики остаётся прямое "
              "микологическое исследование (Direct Microscopic Examination, DME) — "
              "микроскопия препарата, обработанного раствором едкого кали, или "
              "окрашенного препарата. Однако интерпретация таких препаратов "
              "субъективна и требует высокой квалификации специалиста: морфология "
              "грибковых элементов (септированные гифы, артроконидии, почкующиеся "
              "дрожжевые клетки) различается тонкими деталями, а качество препарата "
              "и окраски сильно варьирует. Автоматизация этого этапа с помощью "
              "глубокого обучения позволяет ускорить диагностику и снизить "
              "зависимость от человеческого фактора.")
    para(doc, "Целью настоящей курсовой работы является исследование возможностей "
              "применения глубокого обучения для решения задачи классификации "
              "микроскопических изображений грибковых элементов по данным открытого "
              "датасета DeFungi [1, 2].")
    para(doc, "Для достижения поставленной цели решаются следующие задачи:")
    bullets(doc, [
        "загрузить и изучить датасет DeFungi, провести разведочный анализ данных "
        "(EDA): определить распределение по классам, выявить дисбаланс, проанализировать "
        "размеры, цветовые каналы и особенности изображений;",
        "разработать и реализовать pipeline предобработки данных: масштабирование, "
        "нормализация и аугментация (изменение яркости, контраста, повороты, отражения);",
        "реализовать и обучить простую свёрточную нейронную сеть «с нуля» (подход 1);",
        "реализовать и дообучить на целевом датасете предобученную на ImageNet "
        "архитектуру EfficientNet-B0 (подход 2, трансферное обучение);",
        "реализовать продвинутый подход — признаки самообученной модели DINOv2 "
        "с обучаемой attention-головой (подход 3);",
        "провести сравнительный анализ всех подходов по метрикам точности "
        "(Accuracy, Precision, Recall, F1, ROC-AUC) и вычислительной эффективности;",
        "выполнить анализ интерпретируемости лучшей модели (Grad-CAM) и оценить "
        "устойчивость моделей к искажениям входных данных (шум, яркость, контраст, "
        "артефакты JPEG-сжатия).",
    ])
    para(doc, "Объектом исследования являются методы глубокого обучения для анализа "
              "изображений. Предметом исследования — классификация микроскопических "
              "изображений грибковых элементов по их морфологии.")
    para(doc, "Работа состоит из введения, девяти разделов, заключения, списка "
              "использованных источников и приложений. В первом разделе приведены "
              "теоретические сведения, во втором — описание датасета и разведочный "
              "анализ, в третьем — методика экспериментов, в разделах 4–6 — три "
              "подхода к решению задачи (включая архитектурные схемы и кривые "
              "обучения), в разделах 7–9 — сравнительный анализ, интерпретируемость "
              "и устойчивость моделей. Листинги программного кода приведены в "
              "приложении Б.")


def add_ch1(doc):
    h1(doc, "1. Теоретические основы глубокого обучения")
    h2(doc, "1.1. Задача классификации изображений")
    para(doc, "Классификация изображений — задача отнесения входного изображения "
              "к одному из заранее заданных классов. В биомедицинском анализе она "
              "соответствует, например, определению вида микроорганизма, степени "
              "злокачественности ткани или морфологического типа клеточных "
              "структур. Многоклассовая классификация с K классами формализуется "
              "как обучение отображения f: X → {1, …, K}, минимизирующего "
              "эмпирический риск на обучающей выборке. Современные решения задачи "
              "строятся на свёрточных и трансформерных архитектурах, обучаемых "
              "методом стохастического градиентного спуска с обратным "
              "распространением ошибки [3, 4].")
    h2(doc, "1.2. Свёрточные нейронные сети")
    para(doc, "Свёрточные нейронные сети (CNN) используют локальные операторы "
              "свёртки, разделяемые по всему изображению, что обеспечивает "
              "компактность модели и инвариантность к сдвигам. Типовая CNN "
              "чередует свёрточные слои (извлечение признаков), пакетную "
              "нормализацию [6], нелинейности ReLU и подвыборку (pooling); "
              "глобальное усреднение признаков (Global Average Pooling) и "
              "полносвязный слой формируют распределение вероятностей классов. "
              "Глубокие остаточные сети ResNet [5] позволили обучать десятки "
              "слоёв за счёт тождественных связей и стали базовыми архитектурами "
              "компьютерного зрения.")
    h2(doc, "1.3. Трансферное обучение")
    para(doc, "Трансферное обучение (transfer learning) переносит знания, "
              "полученные моделью на большой общей выборке (ImageNet, "
              "более 1,2 млн изображений, 1000 классов), на целевую задачу с "
              "малым числом примеров [3, 4]. Типовая схема: заменить классификатор "
              "новой головой, обучить её при замороженном backbone (feature "
              "extraction), затем дообучить всю сеть с малой скоростью обучения "
              "(fine-tuning). EfficientNet-B0 [7] — компактная архитектура, "
              "полученная автоматизированным нейронным поиском архитектур и "
              "компаундным масштабированием глубины, ширины и разрешения; она "
              "достигает высокого качества при ~5,3 млн параметров и часто "
              "используется в медицинских применениях [7].")
    h2(doc, "1.4. Визуальные трансформеры, самообучение и механизмы внимания")
    para(doc, "Визуальный трансформер (ViT) [8] трактует изображение как "
              "последовательность патч-токенов и обрабатывает её многослойным "
              "механизмом само-внимания [9]: каждый токен «смотрит» на все "
              "остальные, что даёт глобальное receptive field уже в первом слое. "
              "Модели DINOv2 [10] обучаются самообучением (self-supervised "
              "learning) без разметки: на сотнях миллионов неразмеченных "
              "изображений решаются задачи предсказания характеристик патчей и "
              "различения изображений (self-distillation). Полученные признаки "
              "обладают свойством «фундаментальности» — они хорошо переносятся "
              "на новые домены, включая микроскопию. Для целевой задачи достаточно "
              "заморозить такую модель и обучить сверху лёгкую голову; механизм "
              "внимания над патч-токенами позволяет дополнительно получить "
              "интерпретируемую карту «внимания» модели.")


def add_ch2(doc):
    h1(doc, "2. Датасет DeFungi и разведочный анализ данных")
    h2(doc, "2.1. Описание датасета")
    para(doc, "Для исследования использован открытый датасет DeFungi [1, 2] — "
              "изображения прямого микологического исследования (DME) препаратов "
              "поверхностных грибковых инфекций, собранные в микологической "
              "лаборатории LEMM (Колумбия). Исходные фотографии снимались "
              "компактной камерой через окуляр микроскопа с увеличением от 10× до "
              "1000×; затем автоматическими процедурами кадрирования из них "
              "получены фрагменты 500×500 пикселей, размеченные специалистами на "
              "пять классов морфологии грибковых элементов (класс H4 в нумерации "
              "авторов отсутствует). Всего датасет содержит 9114 изображений; "
              "распределение по классам приведено в табл. 1.")
    counts = R["eda"]["counts"]
    table(doc,
          ["Класс", "Морфологическая характеристика", "Изображений", "Доля, %"],
          [["H1", "Извитые септированные гиалиновые гифы (TSH), дерматофиты",
            str(counts["H1"]), fmt(counts["H1"] / 9114 * 100, 1)],
           ["H2", "Чётковидные септированные гифы с артроконидиями (BASH)",
            str(counts["H2"]), fmt(counts["H2"] / 9114 * 100, 1)],
           ["H3", "Группы и мозаики артроконидий (GMA), дерматофиты",
            str(counts["H3"]), fmt(counts["H3"] / 9114 * 100, 1)],
           ["H5", "Септированные гифы с хламидоконидиями (SHC), плесневые грибы",
            str(counts["H5"]), fmt(counts["H5"] / 9114 * 100, 1)],
           ["H6", "Широкие коричневые дематиевые гифы (BBH)",
            str(counts["H6"]), fmt(counts["H6"] / 9114 * 100, 1)]],
          "Классы датасета DeFungi")
    para(doc, "Задача, таким образом, является многоклассовой классификацией "
              "изображений (5 классов). Распределение классов и выборок показано "
              "на рис. 1.")
    figure(doc, FIGS / "eda" / "class_distribution.png",
           "Распределение изображений по классам и выборкам", 13.5)
    h2(doc, "2.2. Распределение классов и размеры изображений")
    para(doc, f"Датасет существенно несбалансирован: наибольший класс H1 содержит "
              f"{counts['H1']} изображений ({fmt(counts['H1'] / 9114 * 100, 1)} %), "
              f"наименьший H6 — {counts['H6']} ({fmt(counts['H6'] / 9114 * 100, 1)} %), "
              "то есть соотношение крайних классов составляет примерно 6:1. "
              "Простая accuracy в таких условиях смещена в сторону доминирующего "
              "класса: константное предсказание H1 даёт точность около 48 %. По "
              "этой причине при обучении применяются веса классов в функции потерь, "
              "а при оценке — макро-усреднённые метрики (см. раздел 3.2).")
    para(doc, "Все изображения датасета имеют одинаковый размер 500×500 пикселей "
              "и трёхканальный формат RGB, поэтому необходимость в приведении "
              "размеров отсутствует; при подаче в нейросетевые модели кадры "
              "масштабируются к входному размеру моделей 224×224 пикселя. "
              "Разрешение исходных кадров достаточно для выявления морфологических "
              "признаков: септы (перегородки) гиф, чётковидную структуру и "
              "пигментацию видно при масштабировании без потери деталей.")
    h2(doc, "2.3. Цветовые характеристики")
    stats = R["eda"]["color_stats"]
    para(doc, "Препараты DME снимаются как без окраски (нативные препараты), так и "
              "с различными красителями, поэтому цветовая гамма классов различается "
              "заметно (рис. 2). Средние интенсивности каналов и показатели "
              "яркости/насыщенности по классам приведены в табл. 2. Наиболее "
              "контрастно выделяется класс H6: широкий коричневый пигмент даёт "
              f"наивысшую насыщенность ({fmt(stats['H6']['sat'], 3)}) и характерное "
              "соотношение R > G > B. Классы H2 и H5 окрашены синим красителем "
              "(высокая доля синего канала), класс H3 — жёлто-золотистый. Однако "
              "внутри каждого класса гамма варьирует в широких пределах, поэтому "
              "цвет сам по себе не является надёжным признаком: модели должны "
              "опираться на морфологию структур.")
    table(doc,
          ["Класс", "R", "G", "B", "Яркость", "Насыщенность"],
          [[c, fmt(stats[c]["r"]), fmt(stats[c]["g"]), fmt(stats[c]["b"]),
            fmt(stats[c]["bright"]), fmt(stats[c]["sat"])]
           for c in config.CLASSES],
          "Средние цветовые характеристики по классам")
    figure(doc, FIGS / "eda" / "color_per_class.png",
           "Средняя интенсивность каналов, яркость и насыщенность по классам", 15.0)
    h2(doc, "2.4. Примеры изображений")
    para(doc, "Примеры изображений всех классов приведены на рис. 3. Видно, что "
              "изображения существенно различаются по качеству: присутствуют "
              "расфокусированные кадры, перекрывающиеся элементы (клетки эпителия, "
              "слизь), артефакты окраски и наложения структур. Морфология грибковых "
              "элементов является решающим признаком: извитые разветвлённые гифы "
              "(H1), чётковидные цепочки артроконидий (H2), плотные мозаики конидий "
              "(H3), гифы с утолщениями-хламидоконидиями (H5) и широкие "
              "пигментированные гифы (H6).")
    figure(doc, FIGS / "eda" / "samples.png",
           "Примеры изображений классов датасета DeFungi", 13.5)
    h2(doc, "2.5. Pipeline предобработки и аугментации")
    para(doc, "Разработанный pipeline предобработки включает: чтение изображения и "
              "приведение к трёхканальному RGB; для обучающей выборки — случайное "
              "кадрирование с масштабом 70–100 % (RandomResizedCrop) до размера "
              "224×224, отражения по горизонтали и вертикали, поворот до 10°, "
              "случайные изменения яркости и контраста (±20 %) и насыщенности "
              "(±10 %); для валидации и теста — детерминированное масштабирование "
              "224×224. Затем значения приводятся к диапазону [0; 1] и "
              "нормализуются по статистикам ImageNet (μ = (0,485; 0,456; 0,406), "
              "σ = (0,229; 0,224; 0,225)) — это необходимо для корректной работы "
              "предобученных моделей и унифицирует вход всех трёх подходов. "
              "Аугментации увеличивают эффективное разнообразие обучающей выборки "
              "и снижают переобучение [12].")
    para(doc, "Дополнительно при формировании батчей для функции потерь "
              "CrossEntropyLoss вычисляются веса классов, обратно "
              "пропорциональные частотам в обучающей выборке и нормированные "
              "так, чтобы среднее значение веса равнялось единице. Это "
              "компенсирует доминирование класса H1 и повышает чувствительность "
              "модели к редким классам H5 и H6. Все преобразования реализованы "
              "в модуле data.py; разбиение на выборки фиксируется файлом "
              "data/splits.csv и воспроизводится при seed = 42.")
    para(doc, "Таким образом, по итогам разведочного анализа и проектирования "
              "pipeline сформулированы требования к экспериментам: единый вход "
              "224×224 с нормализацией ImageNet; обязательная аугментация на "
              "обучении; макро-усреднённые метрики и веса классов; сравнение "
              "трёх архитектур на одном и том же стратифицированном разбиении. "
              "Эти требования реализованы в методике раздела 3.")


def add_ch3(doc):
    h1(doc, "3. Методика проведения экспериментов")
    h2(doc, "3.1. Общая схема")
    para(doc, "Все модели обучаются по единой схеме на одних и тех же выборках. "
              "Датасет разделён стратифицированно на обучающую (70 %), "
              "валидационную (15 %) и тестовую (15 %) части (табл. 3); seed = 42. "
              "Тест используется однократно. В CrossEntropy заданы веса классов; "
              "оптимизатор – AdamW (затухание весов 10⁻⁴, косинусное расписание). "
              "Обучение останавливается, если val macro-F1 не растёт 6 эпох; "
              "сохраняется лучший чекпоинт.")
    table(doc,
          ["Класс", "train", "val", "test", "Всего"],
          [[c,
            str(int(((R["splits"]["class"] == c) & (R["splits"]["split"] == "train")).sum())),
            str(int(((R["splits"]["class"] == c) & (R["splits"]["split"] == "val")).sum())),
            str(int(((R["splits"]["class"] == c) & (R["splits"]["split"] == "test")).sum())),
            str(int((R["splits"]["class"] == c).sum()))]
           for c in config.CLASSES],
          "Состав выборок после стратифицированного разбиения",
          keep_together=True)
    h2(doc, "3.2. Метрики качества")
    para(doc, "На тестовой выборке вычисляются метрики scikit-learn [14]. "
              "Accuracy – доля правильных ответов:")
    formula(doc, r"\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}", section=3)
    para(doc, "Precision (точность) для класса c:")
    formula(doc, r"\mathrm{Precision}=\frac{TP}{TP+FP}", section=3)
    para(doc, "Recall (полнота) для класса c:")
    formula(doc, r"\mathrm{Recall}=\frac{TP}{TP+FN}", section=3)
    para(doc, "F1-мера – гармоническое среднее точности и полноты "
              "(макро-усреднение по классам):")
    formula(doc, r"F_{1}=\frac{2\cdot\mathrm{Precision}\cdot\mathrm{Recall}}"
                 r"{\mathrm{Precision}+\mathrm{Recall}}", section=3)
    para(doc, "Дополнительно: ROC-AUC (one-vs-rest, macro), F1 weighted, "
              "матрицы ошибок; для эффективности – число параметров, размер "
              "чекпоинта, латентность инференса и время обучения.")
    h2(doc, "3.3. Программная и аппаратная среда")
    para(doc, "Эксперименты выполнены на CPU (Intel Core i5-13420H, 16 ГБ ОЗУ) "
              "под Windows 11. Использованы PyTorch [13], timm [15], "
              "scikit-learn [14] (табл. 4); код – в приложении Б.")
    table(doc,
          ["Компонент", "Версия / описание"],
          [["Операционная система", "Windows 11"],
           ["Python", "3.14"],
           ["PyTorch / torchvision", "2.15 (CPU) / 0.29"],
           ["timm (реализация DINOv2)", "1.0.31"],
           ["scikit-learn (метрики)", "1.8"],
           ["Pillow, pandas, matplotlib", "11.x / 2.x / 3.x"]],
          "Программная среда экспериментов",
          keep_together=True)


def add_ch4(doc):
    h1(doc, "4. Базовая свёрточная сеть, обучаемая с нуля")
    h2(doc, "4.1. Архитектура")
    para(doc, "Базовая модель — компактная CNN без предобученных весов. Она "
              "состоит из четырёх однотипных блоков «свёртка 3×3 → пакетная "
              "нормализация → ReLU → max-pooling 2×2» с нарастающим числом "
              "каналов 32–64–128–256, после чего следует глобальное усреднение, "
              "отсекающий слой Dropout (p = 0,5) и полносвязный слой на 5 классов "
              f"(табл. 5). Входной размер – 224×224; суммарно модель содержит "
              f"{fmt(CMP['baseline']['params_mln'], 2)} млн параметров. "
              "Состав слоёв приведён в табл. 5, схема архитектуры – на рис. ниже.")
    table(doc,
          ["Слой", "Выход"],
          [["Conv2d 3×3 + BN + ReLU + MaxPool", "32 × 112 × 112"],
           ["Conv2d 3×3 + BN + ReLU + MaxPool", "64 × 56 × 56"],
           ["Conv2d 3×3 + BN + ReLU + MaxPool", "128 × 28 × 28"],
           ["Conv2d 3×3 + BN + ReLU + MaxPool", "256 × 14 × 14"],
           ["Global Average Pooling", "256"],
           ["Dropout(0,5) + Linear", "5"]],
          "Архитектура базовой CNN")
    figure(doc, CURVES / "arch_baseline.png",
           "Схема архитектуры базовой CNN", 14.0)
    h2(doc, "4.2. Результаты обучения")
    hist = R["hist_baseline"]
    best = max(hist, key=lambda h: h["val_macro_f1"])
    para(doc, f"Модель обучалась до {len(hist)} эпох (максимум 12) со скоростью "
              f"обучения 10⁻³ и batch 32. Лучший валидационный macro-F1 "
              f"{fmt(best['val_macro_f1'])} достигнут на эпохе {best['epoch']}; "
              f"суммарное время обучения — около {train_time('baseline')} минут "
              "(по ~4 минуты на эпоху на CPU). Ниже приведены отдельные кривые "
              "обучения: функция потерь, точность и macro-F1 на обучающей и "
              "валидационной выборках. Разрыв между train- и val-кривыми невелик — "
              "аугментация и Dropout сдерживают переобучение. Итоговые метрики на "
              "тестовой выборке — в разделе 7.")
    add_model_curves(doc, "baseline", "Baseline CNN")


def add_ch5(doc):
    h1(doc, "5. Трансферное обучение на базе EfficientNet-B0")
    h2(doc, "5.1. Архитектура и модификация")
    para(doc, "Во втором подходе используется EfficientNet-B0, предобученная на "
              "ImageNet [7]. Архитектура построена на MBConv-блоках с механизмом "
              "сжатия–возбуждения (SE) и компаундным масштабированием глубины, "
              "ширины и разрешения (рис. ниже). В каждом блоке MBConv вход "
              "складывается с выходом проекции 1×1 по остаточной связи. "
              "Стандартная полносвязная голова заменена линейным слоем на "
              "5 классов; вход — 224×224.")
    figure(doc, CURVES / "arch_efficientnet.png",
           "Схема архитектуры EfficientNet-B0 и блока MBConv", 15.5)
    para(doc, "Обучение выполнено в два этапа. На первом этапе backbone "
              "заморожен и обучается только новая голова (5 эпох, скорость 10⁻³). "
              "На втором этапе размораживается вся сеть, а скорость обучения "
              "снижается до 10⁻⁴, чтобы не разрушить предобученные признаки "
              "(до 4 эпох с той же ранней остановкой). Обучаемые параметры на "
              "первом этапе — около 6,4 тыс. (голова), на втором — все "
              f"{fmt(CMP['efficientnet']['params_mln'], 1)} млн.")
    h2(doc, "5.2. Результаты обучения")
    hist = R["hist_efficientnet"]
    stage1 = hist[:config.EPOCHS_TL_FROZEN]
    best1 = max(stage1, key=lambda h: h["val_macro_f1"])
    best = max(hist, key=lambda h: h["val_macro_f1"])
    para(doc, f"На первом этапе (замороженный backbone) модель достигла "
              f"валидационного macro-F1 {fmt(best1['val_macro_f1'], 2)} — "
              "предобученные признаки ImageNet неплохо переносятся на микроскопию "
              "и без дообучения. Дообучение всей сети позволило значительно "
              f"улучшить качество: лучший валидационный macro-F1 {fmt(best['val_macro_f1'])} "
              f"на эпохе {best['epoch']} (всего выполнено {len(hist)} эпох, "
              f"~{train_time('efficientnet')} минут на CPU). Кривые функции потерь, "
              "точности и macro-F1 приведены на следующих рисунках; заметный "
              "скачок качества соответствует переходу ко второму этапу "
              "(размораживание backbone).")
    add_model_curves(doc, "efficientnet", "EfficientNet-B0")


def add_ch6(doc):
    h1(doc, "6. Самообученные признаки DINOv2 с attention-головой")
    h2(doc, "6.1. Архитектура")
    para(doc, "Третий подход объединяет два современных компонента: "
              "самообученную модель DINOv2 ViT-S/14 [10] и обучаемый механизм "
              "внимания [9]. Схема пайплайна, блока ViT и attention-головы "
              "приведена на рисунке ниже.")
    figure(doc, CURVES / "arch_dinov2.png",
           "Схема архитектуры DINOv2 ViT-S/14 с attention-головой", 15.5)
    para(doc, "Изображение 224×224 разбивается на 256 патчей 14×14, которые "
              "вместе с CLS-токеном образуют последовательность из 257 токенов "
              "размерности 384. Каждый из 12 блоков ViT содержит многоголовое "
              "самовнимание (MSA), полносвязный блок MLP, нормализацию "
              "LayerNorm и остаточные связи вокруг MSA и MLP. Модель DINOv2 "
              "предобучена самообучением на неразмеченных изображениях, поэтому "
              "её признаки хорошо переносятся на микроскопию. Так как backbone "
              "заморожен, признаки всех 9114 изображений предвычисляются "
              "однократно (около 12 минут на CPU) и сохраняются в файле "
              "dinov2_features.npz — это делает обучение головы практически "
              "мгновенным и исключает повторные проходы ViT. На целевом "
              "датасете обучается только attention-голова; веса внимания "
              "дополнительно дают интерпретируемую карту по патчам.")
    para(doc, "Attention-голова формирует взвешенную сумму патч-токенов с "
              "обучаемым запросом q. Веса внимания вычисляются по формуле "
              "скалированного скалярного произведения:")
    formula(doc, r"\alpha_{t}=\mathrm{softmax}\left(\frac{q^{T} t_{t}}{\sqrt{d}}\right)",
            section=6)
    para(doc, "Взвешенная сумма патч-токенов:")
    # фигурные скобки у суммы обязательны: иначе OMML даёт пустой m:e и «квадратики»
    formula(doc, r"v=\sum_{t}{\alpha_{t}\cdot t_{t}}", section=6)
    para_mix(doc, [
        "где ", ("m", r"t_{t}"),
        " – патч-токены (без CLS-токена), d = 384. Суммарный вектор v "
        "размерности 384 конкатенируется с CLS-токеном той же размерности, "
        "поэтому на вход классификатора подаётся вектор 384 + 384 = 768. "
        "После конкатенации вектор проходит слой нормализации (LayerNorm) и "
        "подаётся в двухслойный MLP-классификатор (768 → 256 → 5). "
        f"Обучаются только параметры головы – {fmt(CMP['dinov2']['trainable_mln'], 2)} "
        f"млн из {fmt(CMP['dinov2']['params_mln'], 1)} млн параметров всей "
        "системы; веса ", ("m", r"\alpha_{t}"),
        " дополнительно дают интерпретируемую карту внимания по патчам "
        "(раздел 8). Голова обучалась до 40 эпох "
        "(batch 128, скорость 5·10⁻⁴) с той же ранней остановкой.",
    ])
    h2(doc, "6.2. Результаты обучения")
    hist = R["hist_dinov2"]
    best = max(hist, key=lambda h: h["val_macro_f1"])
    para(doc, f"Обучение attention-головы на предвычисленных признаках заняло "
              f"около двух минут; лучший валидационный macro-F1 "
              f"{fmt(best['val_macro_f1'])} достигнут на эпохе {best['epoch']}. "
              "Отметим, что при этом собственно обученных параметров в 20 раз "
              "меньше, чем у полностью дообученной EfficientNet-B0, что подтверждает "
              "силу самообученных признаков DINOv2 на домене микроскопии. Кривые "
              "функции потерь, точности и macro-F1 приведены ниже.")
    add_model_curves(doc, "dinov2", "DINOv2 + attention")


def add_ch7(doc):
    h1(doc, "7. Сравнительный анализ моделей")
    h2(doc, "7.1. Сравнение по метрикам качества")
    para(doc, f"Итоговые метрики всех трёх моделей на отложенной тестовой выборке "
              f"({len(R['splits'][R['splits']['split'] == 'test'])} изображений) "
              "приведены в табл. 6. Наилучшее качество показала модель DINOv2 "
              "с attention-головой "
              f"(Accuracy {fmt(CMP['dinov2']['accuracy'])}, macro-F1 "
              f"{fmt(CMP['dinov2']['f1_macro'])}, ROC-AUC "
              f"{fmt(CMP['dinov2']['roc_auc_macro'])}); EfficientNet-B0 лишь "
              f"незначительно уступает ей (Accuracy {fmt(CMP['efficientnet']['accuracy'])}, "
              f"macro-F1 {fmt(CMP['efficientnet']['f1_macro'])}), при этом "
              "инференс этой модели вдвое быстрее. Базовая CNN «с нуля» "
              "закономерно отстаёт по всем метрикам.")
    rows = []
    names = {"baseline": "Baseline CNN (с нуля)",
             "efficientnet": "EfficientNet-B0 (transfer)",
             "dinov2": "DINOv2 ViT-S/14 + attention"}
    for n in ["baseline", "efficientnet", "dinov2"]:
        r = CMP[n]
        rows.append([names[n], fmt(r["accuracy"]), fmt(r["precision_macro"]),
                     fmt(r["recall_macro"]), fmt(r["f1_macro"]),
                     fmt(r["f1_weighted"]), fmt(r["roc_auc_macro"])])
    table(doc, ["Модель", "Accuracy", "Precision", "Recall", "F1 macro",
                "F1 weighted", "ROC-AUC"], rows,
          "Метрики качества моделей на тестовой выборке", font_size=11)
    para(doc, "ROC-кривые по классам (one-vs-rest) показаны на рис. ниже. Для всех "
              "моделей класс H6 разделяется практически идеально — его "
              "пигментированные широкие гифы морфологически уникальны; наиболее "
              "трудными являются пары H1–H2 (оба класса — септированные гифы "
              "дерматофитов) и H3–H5 (конидиальные структуры).")
    figure(doc, FIGS / "roc_curves.png", "ROC-кривые моделей по классам", 15.0)
    h2(doc, "7.2. Матрицы ошибок и анализ предсказаний")
    para(doc, "Матрицы ошибок детализируют структуру ошибок. Основные путаницы "
              "происходят между морфологически близкими классами: часть кадров H2 "
              "классифицируется как H1 (тонкая септированная гифа без явной "
              "чётковидности), а кадры H3 — как H5 (скопления конидий и "
              "хламидоконидии имеют схожую округлую форму). Ошибки между "
              "морфологически далёкими классами (например, H1 и H6) практически "
              "отсутствуют, что согласуется с клинической интерпретацией.")
    figure(doc, FIGS / "confusion_matrices.png",
           "Матрицы ошибок моделей на тестовой выборке", 15.0)
    pc = R["per_class"]
    rows = []
    for c in config.CLASSES:
        row = [c]
        for n in ["baseline", "efficientnet", "dinov2"]:
            r = pc[(pc["model"] == n) & (pc["class"] == c)].iloc[0]
            row.append(fmt(r["f1"]))
        row.append(str(int(pc[pc["class"] == c]["support"].iloc[0])))
        rows.append(row)
    table(doc, ["Класс", "F1 baseline", "F1 EfficientNet", "F1 DINOv2", "Тест"],
          rows, "F1-мера по классам на тестовой выборке")
    para(doc, "Значения F1-меры по отдельным классам (табл. 7) подтверждают "
              "наблюдение: слабее всего модели различают классы H1–H2 и H3–H5, "
              "лучше всего — пигментированный класс H6.")
    h2(doc, "7.3. Вычислительная эффективность")
    rows = []
    for n in ["baseline", "efficientnet", "dinov2"]:
        r = CMP[n]
        rows.append([names[n], fmt(r["params_mln"], 2), fmt(r["trainable_mln"], 2),
                     fmt(r["checkpoint_mb"], 0), fmt(r["latency_ms"], 1),
                     train_time(n)])
    table(doc, ["Модель", "Параметры, млн", "Обучаемые, млн", "Чекпоинт, МБ",
                "Латентность, мс", "Обучение, мин"],
          rows, "Вычислительная эффективность моделей", font_size=11,
          keep_together=True)
    para(doc, "Данные табл. 8 показывают: baseline CNN заметно легче и быстрее "
              "всех (латентность "
              f"{fmt(CMP['baseline']['latency_ms'], 1)} мс), однако проигрывает "
              "в качестве. EfficientNet-B0 представляет компромисс «качество — "
              "скорость»: близкие к лидеру метрики при вдвое меньшей латентности, "
              f"{fmt(CMP['efficientnet']['latency_ms'], 1)} мс на изображение. "
              "Гибрид DINOv2 + attention при инференсе дороже всех "
              f"({fmt(CMP['dinov2']['latency_ms'], 1)} мс — прямой проход ViT), "
              "однако показывает лучшее качество, а обучается только малая голова "
              "(0,2 млн параметров), что делает его удобным при ограниченных "
              "ресурсах дообучения; кроме того, предвычисление признаков позволяет "
              "кэшировать тяжёлую часть вычислений.")


def add_ch8(doc):
    h1(doc, "8. Анализ интерпретируемости: Grad-CAM")
    h2(doc, "8.1. Метод")
    para(doc, "Для объяснения решений CNN-моделей использован метод Grad-CAM "
              "[11]. Градиенты логита целевого класса усредняются по "
              "пространственным координатам карты признаков последнего "
              "свёрточного блока. Полученные веса используются для взвешивания "
              "активаций; результат проходит через ReLU и масштабируется к "
              "размеру изображения. Тепловая карта класса c задаётся формулой:")
    formula(doc, r"L^{c}=\mathrm{ReLU}\left(\sum_{k}{w_{k}^{c} A^{k}}\right)",
            section=8)
    para_mix(doc, [
        "где веса важности каналов вычисляются как среднее градиента "
        "логита ", ("m", r"y^{c}"),
        " по пространственным координатам карты признаков ",
        ("m", r"A^{k}"), ":",
    ])
    formula(doc, r"w_{k}^{c}=\frac{1}{N}\sum_{i}{\sum_{j}"
                 r"{\frac{\partial y^{c}}{\partial A_{ij}^{k}}}}", section=8)
    para_mix(doc, [
        "Здесь ", ("m", r"A^{k}"),
        " – карта признаков канала k; ", ("m", r"y^{c}"),
        " – логит класса c; N – число пространственных позиций; индексы i, j "
        "пробегают высоту и ширину карты признаков. Для модели на базе DINOv2 "
        "карта внимания строится по патч-токенам (16×16) как произведение "
        "весов attention-головы ", ("m", r"\alpha_{t}"),
        " на градиентно-взвешенную значимость токенов (аналог интегральных "
        "градиентов): вклад каждого патча тем выше, чем сильнее модель "
        "опирается на него при агрегации признаков. Результирующие тепловые "
        "карты накладываются на исходные изображения.",
    ])
    h2(doc, "8.2. Результаты")
    para(doc, "Тепловые карты демонстрируют содержательное поведение моделей. "
              "Для класса H3 (мозаики артроконидий) внимание равномерно покрывает "
              "всё поле скопления конидий; для H5 карты концентрируются на "
              "утолщённых элементах-хламидоконидиях; для H6 — на широких "
              "тёмно-коричневых гифах; для H2 — на цепочках конидий. Для класса "
              "H1 (нативный препарат с расфокусированными гифами) модели "
              "активируются на слабоконтрастных гифальных структурах — все три "
              "карты выделяют одни и те же области поля.")
    para(doc, "Сопоставление моделей показывает, что карты baseline CNN более "
              "размыты, тогда как EfficientNet-B0 и DINOv2 дают более "
              "локализованные карты, привязанные к морфологическим элементам. "
              "Это подтверждает, что высокие метрики достигаются за счёт анализа "
              "именно грибковых структур, а не признаков окраски или фона. "
              "Примеры тепловых карт для представителей всех классов приведены "
              "на рис. ниже.")
    figure(doc, FIGS / "gradcam_overview.png",
           "Тепловые карты внимания моделей для представителей всех классов",
           15.0)


def add_ch9(doc):
    h1(doc, "9. Анализ устойчивости к искажениям входных данных")
    h2(doc, "9.1. Методика")
    para(doc, "Устойчивость оценивалась на тестовой выборке при четырёх семействах "
              "искажений, имитирующих вариативность качества микроскопии: "
              "аддитивный гауссов шум (σ = 5, 15, 30), повышение яркости "
              "(+20, +40), ослабление контраста (×0,7, ×0,5) и JPEG-сжатие "
              "(качество 70 и 30). Искажения применяются к исходным изображениям "
              "перед приведением к размеру модели; для каждой комбинации "
              "«модель × искажение» вычисляются Accuracy и macro-F1. Такое "
              "исследование важно для практического применения: реальные "
              "препараты снимаются разными камерами и при разной освещённости.")
    h2(doc, "9.2. Результаты")
    rb = R["robust"]
    rows = []
    for fam, sev, label in [("clean", 0, "Чистый тест"), ("gauss_noise", 15, "Шум σ=15"),
                            ("gauss_noise", 30, "Шум σ=30"), ("brightness", 40, "Яркость +40"),
                            ("contrast", 0.5, "Контраст ×0,5"), ("jpeg", 30, "JPEG q=30")]:
        row = [label]
        for n in ["baseline", "efficientnet", "dinov2"]:
            r = rb[(rb["distortion"] == fam) & (rb["severity"] == sev)
                   & (rb["model"] == n)].iloc[0]
            row.append(fmt(r["accuracy"]))
        rows.append(row)
    table(doc, ["Условие", "Baseline", "EfficientNet", "DINOv2"], rows,
          "Accuracy моделей при искажениях входных данных")
    para(doc, "Результаты для ключевых уровней искажений сведены в табл. 9, "
              "полные кривые устойчивости приведены на рис. ниже. Все модели "
              "стабильны к умеренному изменению яркости и JPEG-сжатию — следствие "
              "аугментаций, имитирующих эти факторы на этапе обучения. Наиболее "
              "опасным искажением оказался сильный гауссов шум: при σ = 30 "
              "точность baseline CNN падает до "
              f"{fmt(rb[(rb['distortion'] == 'gauss_noise') & (rb['severity'] == 30) & (rb['model'] == 'baseline')]['accuracy'].iloc[0])}, "
              f"EfficientNet-B0 — до {fmt(rb[(rb['distortion'] == 'gauss_noise') & (rb['severity'] == 30) & (rb['model'] == 'efficientnet')]['accuracy'].iloc[0])}, "
              f"тогда как гибрид DINOv2 сохраняет {fmt(rb[(rb['distortion'] == 'gauss_noise') & (rb['severity'] == 30) & (rb['model'] == 'dinov2')]['accuracy'].iloc[0])}. "
              "Самообученные признаки DINOv2 по своей природе робастны, так как "
              "получены на сильно аугментированных данных. Ослабление контраста "
              "(×0,5) заметно бьёт по EfficientNet-B0, но почти не влияет на "
              "DINOv2. Baseline CNN, обученная только на целевом датасете, "
              "наиболее чувствительна к внешним искажениям во всех семействах. "
              "Практический вывод: при развёртывании системы в условиях "
              "вариативного качества съёмки предпочтительны модели на основе "
              "самообученных признаков.")
    figure(doc, FIGS / "robustness_curves.png",
           "Зависимость точности моделей от уровня искажений", 15.0)


def add_conclusion(doc):
    h1(doc, "ЗАКЛЮЧЕНИЕ")
    para(doc, "В ходе курсовой работы исследованы возможности применения глубокого "
              "обучения для классификации микроскопических изображений грибковых "
              "элементов по открытому датасету DeFungi (9114 изображений 500×500 "
              "пикселей, пять классов морфологии). Выполнены все этапы "
              "исследования: разведочный анализ данных, разработка pipeline "
              "предобработки и аугментации, реализация и обучение трёх моделей, "
              "сравнительный анализ, оценка интерпретируемости и устойчивости.")
    para(doc, "По результатам разведочного анализа датасет существенно "
              "несбалансирован (доля класса H1 — 48,3 %, H6 — 8,1 %), что учтено "
              "весами классов и выбором макро-усреднённых метрик; классы "
              "различаются цветовой гаммой окраски, однако решающим признаком "
              "является морфология грибковых структур.")
    b, e, d = CMP["baseline"], CMP["efficientnet"], CMP["dinov2"]
    para(doc, f"Реализованы и обучены три модели по единой схеме: базовая CNN "
              f"«с нуля» ({fmt(b['params_mln'], 2)} млн параметров), EfficientNet-B0 "
              f"с трансферным обучением ImageNet и гибрид «замороженный DINOv2 "
              f"ViT-S/14 + attention-голова». Лучшие результаты показал гибрид "
              f"DINOv2: Accuracy {fmt(d['accuracy'])}, macro-F1 "
              f"{fmt(d['f1_macro'])}, ROC-AUC {fmt(d['roc_auc_macro'])} при обучении "
              f"только 0,2 млн параметров головы. EfficientNet-B0 показала близкий "
              f"результат (Accuracy {fmt(e['accuracy'])}, macro-F1 "
              f"{fmt(e['f1_macro'])}) при вдвое меньшей латентности инференса. "
              f"Baseline CNN достигла Accuracy {fmt(b['accuracy'])} при в 5 раз "
              "меньшей латентности — предобученные представления дают значимый "
              "прирост качества на малых и несбалансированных данных.")
    para(doc, "Анализ интерпретируемости методом Grad-CAM подтвердил клинически "
              "осмысленное поведение моделей: внимание концентрируется именно на "
              "грибковых элементах соответствующей морфологии. Оценка устойчивости "
              "показала высокую стабильность моделей к шуму, изменению яркости и "
              "JPEG-сжатию; критическим фактором оказалось сильное падение "
              "контраста, при котором морфологические признаки перестают быть "
              "различимыми.")
    para(doc, "Ограничения работы: кадры датасета вырезаны из исходных препаратов, "
              "поэтому возможна корреляция выборок через общие исходные "
              "фотографии; обучение выполнялось на CPU, что ограничило перебор "
              "гиперпараметров и использование более крупных архитектур (ViT-B, "
              "DINOv3). Направления дальнейших исследований: деликатное "
              "разбиение по исходным пациентам/препаратам, балансировка выборки "
              "(oversampling, focal loss), тонкая настройка ViT на целевом "
              "домене и детекция грибковых элементов с локализацией.")


# Библиографические описания по ГОСТ / методичке ВГУ (прил. 9):
# номера — в порядке появления ссылок в тексте;
# 1–3 автора — с фамилии; 4+ авторов — с заглавия и [и др.].
SOURCES = [
    "Pineda Sopo C. J. DeFungi: Direct Mycological Examination of Microscopic "
    "Fungi Images / C. J. Pineda Sopo, F. Hajati, S. Gheisari. – "
    "arXiv:2109.07322. – 2021. – 12 p.",
    "DeFungi Dataset // UCI Machine Learning Repository : [сайт]. – "
    "URL: https://archive.ics.uci.edu/dataset/773/defungi "
    "(дата обращения: 19.11.2026).",
    "LeCun Y. Deep learning / Y. LeCun, Y. Bengio, G. Hinton // Nature. – "
    "2015. – Vol. 521. – P. 436–444.",
    "Goodfellow I. Deep Learning / I. Goodfellow, Y. Bengio, A. Courville. – "
    "Cambridge : MIT Press, 2016. – 800 p.",
    "Deep Residual Learning for Image Recognition / K. He [и др.] // "
    "Proc. IEEE CVPR. – 2016. – P. 770–778.",
    "Ioffe S. Batch Normalization: Accelerating Deep Network Training by "
    "Reducing Internal Covariate Shift / S. Ioffe, C. Szegedy // Proc. ICML. – "
    "2015. – P. 448–456.",
    "Tan M. EfficientNet: Rethinking Model Scaling for Convolutional Neural "
    "Networks / M. Tan, Q. V. Le // Proc. ICML. – 2019. – P. 6105–6114.",
    "An Image is Worth 16×16 Words: Transformers for Image Recognition "
    "at Scale / A. Dosovitskiy [и др.] // Proc. ICLR. – 2021.",
    "Attention Is All You Need / A. Vaswani [и др.] // Advances in Neural "
    "Information Processing Systems. – 2017. – P. 5998–6008.",
    "DINOv2: Learning Robust Visual Features without Supervision / "
    "M. Oquab [и др.] // Transactions on Machine Learning Research. – 2024.",
    "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based "
    "Localization / R. R. Selvaraju [и др.] // Proc. IEEE ICCV. – 2017. – "
    "P. 618–626.",
    "Shorten C. A survey on Image Data Augmentation for Deep Learning / "
    "C. Shorten, T. M. Khoshgoftaar // Journal of Big Data. – 2019. – "
    "Vol. 6, № 48. – 48 p.",
    "PyTorch: An Imperative Style, High-Performance Deep Learning Library / "
    "A. Paszke [и др.] // Advances in Neural Information Processing Systems. – "
    "2019. – P. 8026–8037.",
    "Scikit-learn: Machine Learning in Python / F. Pedregosa [и др.] // "
    "Journal of Machine Learning Research. – 2011. – Vol. 12. – P. 2825–2830.",
    "PyTorch Image Models (timm) / R. Wightman : [сайт]. – "
    "URL: https://github.com/huggingface/pytorch-image-models "
    "(дата обращения: 19.11.2026).",
]


def add_sources(doc):
    h1(doc, "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ")
    src_items(doc, SOURCES)


def add_code_block(doc, path: Path, title: str) -> None:
    para(doc, title)
    text = path.read_text(encoding="utf-8")
    # не раздувать документ сверх меры: обрезать очень длинные файлы
    lines = text.splitlines()
    if len(lines) > 320:
        lines = lines[:320] + ["", f"# … остаток файла ({path.name}) опущен …"]
    for ln in lines:
        # Word плохо переносит сверхдлинные строки
        chunk = ln if len(ln) <= 110 else ln[:107] + "..."
        chunk = _fix_dashes(chunk)
        p = doc.add_paragraph(chunk if chunk.strip() else " ", style="Код")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)


def add_appendix_a(doc):
    h1(doc, "ПРИЛОЖЕНИЕ А")
    # название приложения отдельной строкой по центру
    ttl = doc.add_paragraph(style="Normal")
    ttl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ttl.paragraph_format.first_line_indent = Cm(0)
    r = ttl.add_run("Структура проекта и инструкция по запуску")
    r.font.bold = True

    para(doc, "Исходный код проекта организован по модульному принципу; все "
              "эксперименты воспроизводятся последовательным запуском скриптов "
              "из каталога code/ (Python 3.14, зависимости — requirements.txt).")
    code_lines = [
        "code/",
        "├── config.py             # пути, классы, гиперпараметры",
        "├── prepare_data.py       # разбиение 70/15/15 -> data/splits.csv",
        "├── eda.py                # разведочный анализ -> reports/eda/",
        "├── data.py               # Dataset, transforms, аугментации",
        "├── models.py             # три модели исследования",
        "├── extract_features.py   # признаки DINOv2 -> data/*.npz",
        "├── train.py              # обучение (--model <имя>)",
        "├── evaluate.py           # метрики теста, ROC, сравнение",
        "├── gradcam.py            # Grad-CAM и attention-карты",
        "├── robustness.py         # устойчивость к искажениям",
        "├── plot_curves.py        # кривые обучения и схемы архитектур",
        "├── models/               # чекпоинты *.pt",
        "└── reports/              # графики, таблицы, метрики",
    ]
    for ln in code_lines:
        doc.add_paragraph(ln, style="Код")
    para(doc, "Порядок воспроизведения экспериментов (из каталога code/):")
    for ln in [
        "python prepare_data.py",
        "python eda.py",
        "python train.py --model baseline",
        "python train.py --model efficientnet",
        "python extract_features.py",
        "python train.py --model dinov2",
        "python evaluate.py",
        "python gradcam.py",
        "python robustness.py",
        "python plot_curves.py",
    ]:
        doc.add_paragraph(ln, style="Код")
    para(doc, "Обученные чекпоинты (models/*.pt) содержат веса лучшей по "
              "валидационному macro-F1 эпохи и метаданные (имя модели, список "
              "классов, номер эпохи). Число эпох, скорости обучения и другие "
              "гиперпараметры заданы в config.py; все случайные состояния "
              "зафиксированы (seed = 42).")


def add_appendix_b(doc):
    h1(doc, "ПРИЛОЖЕНИЕ Б")
    ttl = doc.add_paragraph(style="Normal")
    ttl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ttl.paragraph_format.first_line_indent = Cm(0)
    r = ttl.add_run("Листинги программного кода")
    r.font.bold = True

    para(doc, "Ниже приведены исходные тексты основных модулей проекта "
              "(шрифт Consolas, одинарный интервал). Полный комплект скриптов "
              "содержится в каталоге code/ электронного приложения к работе.")

    files = [
        ("Листинг Б.1. Файл config.py", "config.py"),
        ("Листинг Б.2. Файл data.py", "data.py"),
        ("Листинг Б.3. Файл models.py", "models.py"),
        ("Листинг Б.4. Файл train.py", "train.py"),
        ("Листинг Б.5. Файл evaluate.py", "evaluate.py"),
        ("Листинг Б.6. Файл gradcam.py", "gradcam.py"),
    ]
    for title, name in files:
        add_code_block(doc, CODE_DIR / name, title)


def _set_run_font(run, *, size=14, bold=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    run.font.highlight_color = None
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), "Times New Roman")
    rfonts.set(qn("w:cs"), "Times New Roman")


def _reset_paragraph(p, text, *, align, bold=False, size=14,
                     space_before=0, space_after=0):
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    p.alignment = align
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0)
    pf.right_indent = Cm(0)
    pf.line_spacing = 1.0
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if text:
        run = p.add_run(text)
        _set_run_font(run, size=size, bold=bold)
    return p


def _insert_paragraph_after(paragraph, text, **kw):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = docx.text.paragraph.Paragraph(new_p, paragraph._parent)
    return _reset_paragraph(new_para, text, **kw)


def fix_title_page(doc: docx.Document) -> None:
    """Титул: центрированный заголовок без случайных переносов, единые отступы."""
    n_before = len(doc.paragraphs)
    paras = list(doc.paragraphs)
    # шапка вуза — отдельные центрированные строки
    header_lines = [
        "МИНОБРНАУКИ РОССИИ",
        "ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ БЮДЖЕТНОЕ",
        "ОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ",
        "ВЫСШЕГО ОБРАЗОВАНИЯ",
        "«ВОРОНЕЖСКИЙ ГОСУДАРСТВЕННЫЙ УНИВЕРСИТЕТ»",
    ]
    _reset_paragraph(paras[0], header_lines[0],
                     align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=14)
    anchor = paras[0]
    for line in header_lines[1:]:
        anchor = _insert_paragraph_after(
            anchor, line, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=14)

    # после вставки индексы сдвинулись
    paras = list(doc.paragraphs)
    for p in paras:
        t = p.text.replace("\xa0", " ").strip()
        if t.startswith("«ВОРОНЕЖСКИЙ"):
            continue
        if t.startswith("Факультет") or t.startswith("Кафедра"):
            _reset_paragraph(p, t, align=WD_ALIGN_PARAGRAPH.CENTER, size=14)
        elif t.startswith("Направление"):
            _reset_paragraph(
                p, "Направление 02.04.02 Фундаментальная информатика",
                align=WD_ALIGN_PARAGRAPH.CENTER, size=14)
            _insert_paragraph_after(
                p, "и информационные технологии",
                align=WD_ALIGN_PARAGRAPH.CENTER, size=14)
        elif t == "Курсовая работа":
            _reset_paragraph(p, t, align=WD_ALIGN_PARAGRAPH.CENTER,
                             bold=True, size=16, space_before=6)
        elif t.startswith("по курсу"):
            _reset_paragraph(p, t, align=WD_ALIGN_PARAGRAPH.CENTER, size=14)
        elif t.startswith("Тема"):
            _reset_paragraph(p, "Тема", align=WD_ALIGN_PARAGRAPH.CENTER,
                             bold=True, size=14, space_before=12)
            p2 = _insert_paragraph_after(
                p, "«Классификация микроскопических изображений",
                align=WD_ALIGN_PARAGRAPH.CENTER, size=14)
            _insert_paragraph_after(
                p2, "грибковых инфекций методами глубокого обучения»",
                align=WD_ALIGN_PARAGRAPH.CENTER, size=14)
        elif t.startswith("Воронеж"):
            _reset_paragraph(p, "Воронеж 2026",
                             align=WD_ALIGN_PARAGRAPH.CENTER, size=14)

    # блок «Обучающийся / Руководитель» — таблица с одинаковыми колонками
    p_st = p_sv = None
    for p in doc.paragraphs:
        t = p.text.replace("\xa0", " ").strip()
        if t.startswith("Обучающийся") and p_st is None:
            p_st = p
        elif t.startswith("Руководитель от кафедры") and p_sv is None:
            p_sv = p
    if p_st is not None and p_sv is not None:
        tbl = doc.add_table(rows=2, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _clear_table_borders(tbl)
        rows_txt = [
            ("Обучающийся", "2 курс, 13 группа, Толстопятов В. А."),
            ("Руководитель от кафедры",
             "к.т.н., ст. преподаватель Трифонова М. В."),
        ]
        for i, (left, right) in enumerate(rows_txt):
            for j, val in enumerate((left, right)):
                cell = tbl.cell(i, j)
                cell.text = ""
                cp = cell.paragraphs[0]
                cp.alignment = (WD_ALIGN_PARAGRAPH.LEFT if j == 0
                                else WD_ALIGN_PARAGRAPH.LEFT)
                cp.paragraph_format.first_line_indent = Cm(0)
                cp.paragraph_format.left_indent = Cm(0)
                cp.paragraph_format.line_spacing = 1.0
                cp.paragraph_format.space_before = Pt(2)
                cp.paragraph_format.space_after = Pt(2)
                run = cp.add_run(val)
                _set_run_font(run, size=14)
            tbl.rows[i].cells[0].width = Cm(7.2)
            tbl.rows[i].cells[1].width = Cm(9.3)
        p_st._p.addprevious(tbl._tbl)
        p_st._p.getparent().remove(p_st._p)
        p_sv._p.getparent().remove(p_sv._p)
        # две пустые строки непосредственно перед таблицей сведений
        prev = tbl._tbl.getprevious()
        for _ in range(2):
            blank = OxmlElement("w:p")
            tbl._tbl.addprevious(blank)

    # на титуле переносы слов недопустимы
    for p in doc.paragraphs:
        ppr = p._p.get_or_add_pPr()
        sh = OxmlElement("w:suppressAutoHyphens")
        sh.set(qn("w:val"), "true")
        ppr.append(sh)

    # убрать прежнюю строку университета, если она дублирует шапку
    seen_uni = 0
    for p in list(doc.paragraphs):
        t = p.text.strip()
        if t.startswith("«ВОРОНЕЖСКИЙ"):
            seen_uni += 1
            if seen_uni > 1:
                p._p.getparent().remove(p._p)

    # пустые абзацы держим только вокруг таблицы сведений и перед городом
    body = doc.element.body
    children = list(body)
    tbl_el = None
    city_el = None
    theme_el = None
    for child in children:
        if child.tag == qn("w:tbl") and tbl_el is None:
            texts = "".join(child.itertext())
            if "Обучающийся" in texts:
                tbl_el = child
        if child.tag == qn("w:p"):
            txt = "".join(child.itertext()).strip()
            if txt.startswith("грибковых инфекций"):
                theme_el = child
            if txt.startswith("Воронеж"):
                city_el = child
    if theme_el is not None and tbl_el is not None:
        node = theme_el.getnext()
        blanks = []
        while node is not None and node is not tbl_el:
            nxt = node.getnext()
            if node.tag == qn("w:p") and not "".join(node.itertext()).strip():
                blanks.append(node)
            node = nxt
        for extra in blanks[2:]:
            extra.getparent().remove(extra)
        while len([b for b in blanks[:2] if b.getparent() is not None]) < 2:
            blank = OxmlElement("w:p")
            tbl_el.addprevious(blank)
            break
    if tbl_el is not None and city_el is not None:
        node = tbl_el.getnext()
        blanks = []
        while node is not None and node is not city_el:
            nxt = node.getnext()
            if node.tag == qn("w:p") and not "".join(node.itertext()).strip():
                blanks.append(node)
            node = nxt
        for extra in blanks[3:]:
            extra.getparent().remove(extra)
        for _ in range(max(0, 3 - len(blanks))):
            city_el.addprevious(OxmlElement("w:p"))

    print(f"Титульный лист: абзацев {n_before} -> {len(doc.paragraphs)}")


def main():
    if not CURVES.exists() or not (CURVES / "baseline_loss.png").exists():
        raise SystemExit(
            "Нет рисунков curves/: сначала запустите python plot_curves.py")

    Counters.fig = 0
    Counters.tab = 0
    Counters.frm = 0
    Counters.frm_sec = {}

    doc = docx.Document(str(TITLE_PATH))
    fix_title_page(doc)

    setup_styles(doc)
    setup_header(doc)
    try:
        settings = doc.settings.element
        ah = OxmlElement("w:autoHyphenation")
        ah.set(qn("w:val"), "true")
        settings.append(ah)
    except Exception:
        pass

    toc_field(doc)
    add_intro(doc)
    add_ch1(doc)
    add_ch2(doc)
    add_ch3(doc)
    add_ch4(doc)
    add_ch5(doc)
    add_ch6(doc)
    add_ch7(doc)
    add_ch8(doc)
    add_ch9(doc)
    add_conclusion(doc)
    add_sources(doc)
    add_appendix_a(doc)
    add_appendix_b(doc)

    doc.save(str(OUT_PATH))
    print(f"Отчёт сохранён: {OUT_PATH}")
    print(f"Рисунков: {Counters.fig}, таблиц: {Counters.tab}, формул: {Counters.frm}")


if __name__ == "__main__":
    main()
