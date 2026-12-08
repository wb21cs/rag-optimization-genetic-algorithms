"""Deck theme: palette, type scale, grid and python-pptx helpers.

The three presets are the ones in ``.opencode/skills/deck-styles``. The deck
builds with ``paper`` by default; ``configure()`` swaps the tokens for another
look. Figures import the same tokens, so a look change is one flag on both
``figures.py`` and ``build_deck.py``.

House rules encoded here: 16:9 canvas, 0.75 in margins, Arial/Consolas, no
accent bars, no title underlines, no shadows, no gradients, no rounded cards.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

# ---------------------------------------------------------------- looks

LOOKS: dict[str, dict[str, object]] = {
    "paper": {
        "bg": "FFFFFF",
        "ink": "111827",
        "muted": "4B5563",
        "accent": "1F4E79",
        "highlight": "B45309",
        "hairline": "D1D5DB",
        "header_fill": "EEF2F7",
        "highlight_fill": "FEF3C7",
        "baseline_series": "6B7280",
        "title_font": "Arial",
        "body_font": "Arial",
        "code_font": "Consolas",
        "title_pt": 32,
        "body_pt": 22,
        "caption_pt": 12,
        "footer_pt": 10,
    },
    "systems": {
        "bg": "FFFFFF",
        "ink": "0F172A",
        "muted": "475569",
        "accent": "991B1B",
        "highlight": "0F766E",
        "hairline": "CBD5E1",
        "header_fill": "F1F5F9",
        "highlight_fill": "FEF3C7",
        "baseline_series": "6B7280",
        "title_font": "Arial",
        "body_font": "Arial",
        "code_font": "Consolas",
        "title_pt": 32,
        "body_pt": 22,
        "caption_pt": 12,
        "footer_pt": 10,
    },
    "formal": {
        "bg": "FFFFFF",
        "ink": "1A1A1A",
        "muted": "525252",
        "accent": "1F3864",
        "highlight": "B45309",
        "hairline": "BFBFBF",
        "header_fill": "EEF1F6",
        "highlight_fill": "FEF3C7",
        "baseline_series": "6B7280",
        "title_font": "Cambria",
        "body_font": "Cambria",
        "code_font": "Consolas",
        "title_pt": 32,
        "body_pt": 22,
        "caption_pt": 12,
        "footer_pt": 10,
    },
}

LOOK_NAME = "paper"
TOKENS = LOOKS[LOOK_NAME]

# ---------------------------------------------------------------- grid

SLIDE_W = 13.333
SLIDE_H = 7.5
MARGIN = 0.75
CONTENT_W = SLIDE_W - 2 * MARGIN
TITLE_TOP = 0.42
TITLE_H = 1.12
CONTENT_TOP = 1.72
FOOTER_TOP = 7.06

TITLE_PT = 32
BODY_PT = 22
CAPTION_PT = 12
FOOTER_PT = 10

FONT = "Arial"
CODE_FONT = "Consolas"


def _rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def configure(look: str = "paper") -> None:
    """Swap the module-level palette and type tokens for one preset."""
    global LOOK_NAME, TOKENS, BG, INK, MUTED, ACCENT, HIGHLIGHT, HAIRLINE
    global HEADER_FILL, HIGHLIGHT_FILL, BASELINE_SERIES, FONT, CODE_FONT
    global TITLE_PT, BODY_PT, CAPTION_PT, FOOTER_PT

    if look not in LOOKS:
        raise SystemExit(f"unknown look {look!r}; choose from {sorted(LOOKS)}")
    LOOK_NAME = look
    TOKENS = LOOKS[look]
    BG = str(TOKENS["bg"])
    INK = str(TOKENS["ink"])
    MUTED = str(TOKENS["muted"])
    ACCENT = str(TOKENS["accent"])
    HIGHLIGHT = str(TOKENS["highlight"])
    HAIRLINE = str(TOKENS["hairline"])
    HEADER_FILL = str(TOKENS["header_fill"])
    HIGHLIGHT_FILL = str(TOKENS["highlight_fill"])
    BASELINE_SERIES = str(TOKENS["baseline_series"])
    FONT = str(TOKENS["title_font"])
    CODE_FONT = str(TOKENS["code_font"])
    TITLE_PT = int(TOKENS["title_pt"])  # type: ignore[arg-type]
    BODY_PT = int(TOKENS["body_pt"])  # type: ignore[arg-type]
    CAPTION_PT = int(TOKENS["caption_pt"])  # type: ignore[arg-type]
    FOOTER_PT = int(TOKENS["footer_pt"])  # type: ignore[arg-type]


configure(LOOK_NAME)

# ---------------------------------------------------------------- deck


def new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    return prs


def add_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = _rgb(BG)
    return slide


# ---------------------------------------------------------------- text


def _style_run(run, size: int, color: str, bold: bool, italic: bool, font: str) -> None:
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = _rgb(color)


def add_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str | list[str],
    *,
    size: int | None = None,
    color: str | None = None,
    bold: bool = False,
    italic: bool = False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    font: str | None = None,
    line_spacing: float = 1.06,
    space_after: int = 0,
    margins: tuple[float, float, float, float] = (0, 0, 0, 0),
    wrap: bool = True,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.name = "text"
    tf = box.text_frame
    tf.word_wrap = wrap
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left, tf.margin_top, tf.margin_right, tf.margin_bottom = (
        Inches(v) for v in margins
    )
    paragraphs = [text] if isinstance(text, str) else list(text)
    for index, value in enumerate(paragraphs):
        paragraph = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        paragraph.alignment = align
        paragraph.line_spacing = line_spacing
        paragraph.space_after = Pt(space_after)
        run = paragraph.add_run()
        run.text = value
        _style_run(
            run,
            size or BODY_PT,
            color or INK,
            bold,
            italic,
            font or FONT,
        )
    return box


def add_title(slide, text: str):
    box = add_text(
        slide,
        MARGIN,
        TITLE_TOP,
        CONTENT_W,
        TITLE_H,
        text,
        size=TITLE_PT,
        color=ACCENT,
        bold=True,
        anchor=MSO_ANCHOR.TOP,
        line_spacing=0.98,
    )
    box.name = "title"
    return box


def add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[str],
    *,
    size: int | None = None,
    color: str | None = None,
    space_after: int = 10,
):
    box = add_text(
        slide,
        x,
        y,
        w,
        h,
        items,
        size=size or BODY_PT,
        color=color or INK,
        space_after=space_after,
        line_spacing=1.08,
    )
    box.name = "body"
    for paragraph in box.text_frame.paragraphs:
        pPr = paragraph._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.30))))
        pPr.set("indent", str(int(-Inches(0.30))))
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": FONT}))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "\u2022"}))
    return box


def add_caption(slide, text: str, y: float = 6.50, x: float = MARGIN, w: float = CONTENT_W):
    box = add_text(slide, x, y, w, 0.42, text, size=CAPTION_PT, color=MUTED)
    box.name = "caption"
    return box


def add_source(slide, text: str, y: float = 6.86, x: float = MARGIN, w: float = CONTENT_W):
    box = add_text(slide, x, y, w, 0.26, text, size=10, color=MUTED)
    box.name = "source"
    return box


def add_footer(slide, number: int, section: str = "RAG + GA \u00b7 Mini Project"):
    left = add_text(slide, MARGIN, FOOTER_TOP, 7.0, 0.24, section, size=FOOTER_PT, color=MUTED)
    left.name = "footer"
    right = add_text(
        slide,
        SLIDE_W - MARGIN - 1.2,
        FOOTER_TOP,
        1.2,
        0.24,
        f"{number:02d}",
        size=FOOTER_PT,
        color=MUTED,
        align=PP_ALIGN.RIGHT,
    )
    right.name = "footer"


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------- shapes


def add_box(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    sub: str | None = None,
    *,
    accent: bool = False,
    fill: str | None = None,
    title_size: int = 13,
    sub_size: int = 11,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.name = "diagram"
    shape.shadow.inherit = False
    shape.fill.solid()
    shape.fill.fore_color.rgb = _rgb(fill or BG)
    shape.line.color.rgb = _rgb(HIGHLIGHT if accent else HAIRLINE)
    shape.line.width = Pt(1.5 if accent else 0.75)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    first = tf.paragraphs[0]
    first.alignment = PP_ALIGN.CENTER
    first.line_spacing = 1.0
    run = first.add_run()
    run.text = title
    _style_run(run, title_size, HIGHLIGHT if accent else INK, True, False, FONT)
    if sub:
        second = tf.add_paragraph()
        second.alignment = PP_ALIGN.CENTER
        second.line_spacing = 1.0
        sub_run = second.add_run()
        sub_run.text = sub
        _style_run(sub_run, sub_size, MUTED, False, False, FONT)
    return shape


def add_arrow(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str | None = None,
    *,
    head: bool = True,
):
    connector = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    connector.line.color.rgb = _rgb(color or MUTED)
    connector.line.width = Pt(1.25)
    if head:
        ln = connector.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    try:
        connector.shadow.inherit = False
    except AttributeError:
        pass
    return connector


# ---------------------------------------------------------------- tables


def add_table(
    slide,
    rows: list[list[str]],
    x: float,
    y: float,
    col_widths: list[float],
    *,
    font_size: int = 18,
    header_size: int | None = None,
    header_h: float = 0.46,
    row_h: float = 0.42,
    highlight: list[tuple[int, int]] | None = None,
    align: list[PP_ALIGN] | None = None,
):
    nrows, ncols = len(rows), len(rows[0])
    width = sum(col_widths)
    height = header_h + row_h * (nrows - 1)
    shape = slide.shapes.add_table(
        nrows, ncols, Inches(x), Inches(y), Inches(width), Inches(height)
    )
    table = shape.table
    for index, col_w in enumerate(col_widths):
        table.columns[index].width = Inches(col_w)
    table.rows[0].height = Inches(header_h)
    for index in range(1, nrows):
        table.rows[index].height = Inches(row_h)

    tbl = table._tbl
    tblPr = tbl.tblPr
    for child in list(tblPr):
        if child.tag == qn("a:tableStyleId"):
            tblPr.remove(child)
    tblPr.set("firstRow", "1")
    tblPr.set("bandRow", "0")

    highlighted = set(highlight or [])
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.10)
            cell.margin_right = Inches(0.10)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = _rgb(HEADER_FILL)
            elif (r, c) in highlighted:
                cell.fill.fore_color.rgb = _rgb(HIGHLIGHT_FILL)
            else:
                cell.fill.fore_color.rgb = _rgb(BG)
            tf = cell.text_frame
            tf.word_wrap = True
            paragraph = tf.paragraphs[0]
            if align and c < len(align):
                paragraph.alignment = align[c]
            else:
                paragraph.alignment = PP_ALIGN.LEFT
            run = paragraph.add_run()
            run.text = str(value)
            is_header = r == 0
            is_highlight = (r, c) in highlighted
            size = (header_size or font_size) if is_header else font_size
            _style_run(run, size, INK, is_header or is_highlight, False, FONT)
    return table


# ---------------------------------------------------------------- media


def add_picture(slide, path: Path | str, x: float, y: float, max_w: float, max_h: float, alt: str = ""):
    from PIL import Image

    with Image.open(path) as image:
        iw, ih = image.size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    left = x + (max_w - w) / 2
    top = y + (max_h - h) / 2
    picture = slide.shapes.add_picture(
        str(path), Inches(left), Inches(top), Inches(w), Inches(h)
    )
    if alt:
        picture._element.nvPicPr.cNvPr.set("descr", alt)
    return picture


def add_movie(slide, path: Path | str, x: float, y: float, w: float, h: float, poster: Path | str | None = None):
    kwargs = {"mime_type": "video/mp4"}
    if poster:
        kwargs["poster_frame_image"] = str(poster)
    return slide.shapes.add_movie(
        str(path), Inches(x), Inches(y), Inches(w), Inches(h), **kwargs
    )


def set_core_properties(prs: Presentation) -> None:
    props = prs.core_properties
    props.title = "Optimizing RAG with a genetic algorithm"
    props.subject = "Advanced Artificial Intelligence mini project defense"
    props.author = "Medjahri Mohammed Safouane; Abdelouakil BENTERKI; Ines Aini"
    props.keywords = "RAG, genetic algorithm, retrieval, evaluation, reproducible"
    props.comments = "Built by slides/build_deck.py; figures from runs/ and eval/."
