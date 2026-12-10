from __future__ import annotations

import argparse
import html
import importlib.util
import json
import re
from pathlib import Path
from typing import Iterable

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4, LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


def register_fonts(config: dict | None = None) -> tuple[str, str]:
    embedded = (config or {}).get('embedded_japanese_fonts')
    if embedded is not None:
        regular, bold = 'ThesisJapaneseBody', 'ThesisJapaneseHeading'
        for name, path in ((regular, embedded['regular']), (bold, embedded['bold'])):
            pdfmetrics.registerFont(TTFont(name, path, subfontIndex=0))
        pdfmetrics.registerFontFamily(regular, normal=regular, bold=bold, italic=regular, boldItalic=bold)
        pdfmetrics.registerFontFamily(bold, normal=bold, bold=bold, italic=bold, boldItalic=bold)
        return regular, bold
    regular = "HeiseiMin-W3"
    bold = "HeiseiKakuGo-W5"
    pdfmetrics.registerFont(UnicodeCIDFont(regular))
    pdfmetrics.registerFont(UnicodeCIDFont(bold))
    return regular, bold


def inline_markup(text: str) -> str:
    placeholders: list[str] = []

    def hold(value: str) -> str:
        placeholders.append(value)
        return f"@@MDPDF{len(placeholders) - 1}@@"

    text = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        lambda m: hold(html.escape(m.group(1) or m.group(2))),
        text,
    )
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`",lambda m: f'<font name="Courier">{m[1]}</font>' if m[1].isascii() else m[1],text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<link href="\2" color="#1f5c99">\1</link>', text)
    for index, value in enumerate(placeholders):
        text = text.replace(f"@@MDPDF{index}@@", value)
    return text


def split_table_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", stripped)]


def is_table_separator(line: str) -> bool:
    cells = split_table_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells)


class ThesisDocTemplate(BaseDocTemplate):
    def __init__(self, *args, **kwargs):
        self.heading_count = 0
        super().__init__(*args, **kwargs)

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        level = getattr(flowable, "toc_level", None)
        if level is None:
            return
        text = flowable.getPlainText()
        key = getattr(flowable, "bookmark_key", None)
        if key is None:
            key = f"heading-{self.heading_count}"
            flowable.bookmark_key = key
            self.heading_count += 1
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=level > 0)
        self.notify("TOCEntry", (level, text, self.page, key))


def build_styles(config: dict, regular: str, bold: str) -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    font_size = float(config.get("body_font_size", 10.5))
    leading = font_size * float(config.get("line_spacing", 1.7))
    styles = {
        "body": ParagraphStyle(
            "JapaneseBody",
            parent=base["BodyText"],
            fontName=regular,
            fontSize=font_size,
            leading=leading,
            alignment=TA_JUSTIFY,
            wordWrap="CJK",
            spaceAfter=5 * mm,
            allowWidows=0,
            allowOrphans=0,
        ),
        "h1": ParagraphStyle(
            "H1",
            fontName=bold,
            fontSize=18,
            leading=25,
            alignment=TA_LEFT,
            wordWrap="CJK",
            spaceAfter=10 * mm,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2",
            fontName=bold,
            fontSize=14,
            leading=20,
            wordWrap="CJK",
            spaceBefore=7 * mm,
            spaceAfter=4 * mm,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "H3",
            fontName=bold,
            fontSize=12,
            leading=18,
            wordWrap="CJK",
            spaceBefore=5 * mm,
            spaceAfter=3 * mm,
            keepWithNext=True,
        ),
        "h4": ParagraphStyle(
            "H4",
            fontName=bold,
            fontSize=11,
            leading=17,
            wordWrap="CJK",
            spaceBefore=4 * mm,
            spaceAfter=2 * mm,
            keepWithNext=True,
        ),
        "quote": ParagraphStyle(
            "Quote",
            fontName=regular,
            fontSize=font_size - 0.5,
            leading=leading,
            wordWrap="CJK",
            leftIndent=8 * mm,
            rightIndent=4 * mm,
            borderColor=colors.HexColor("#888888"),
            borderWidth=1,
            borderPadding=4 * mm,
            backColor=colors.HexColor("#f5f5f5"),
            spaceAfter=4 * mm,
        ),
        "code": ParagraphStyle(
            "Code",
            fontName=regular,
            fontSize=8.5,
            leading=12,
            wordWrap="CJK",
            leftIndent=3 * mm,
            rightIndent=3 * mm,
            borderColor=colors.HexColor("#cccccc"),
            borderWidth=0.5,
            borderPadding=3 * mm,
            backColor=colors.HexColor("#f7f7f7"),
            spaceAfter=4 * mm,
        ),
        "caption": ParagraphStyle(
            "Caption",
            fontName=regular,
            fontSize=9,
            leading=13,
            alignment=TA_CENTER,
            wordWrap="CJK",
            spaceAfter=4 * mm,
        ),
        "title": ParagraphStyle(
            "TitleJP",
            fontName=bold,
            fontSize=22,
            leading=34,
            alignment=TA_CENTER,
            wordWrap="CJK",
        ),
        "title_meta": ParagraphStyle(
            "TitleMeta",
            fontName=regular,
            fontSize=12,
            leading=22,
            alignment=TA_CENTER,
            wordWrap="CJK",
        ),
    }
    return styles


def resolve_image(source_file: Path, raw_target: str) -> Path | None:
    target = raw_target.strip().split()[0].strip("<>")
    if re.match(r"https?://", target):
        return None
    path = Path(target)
    if not path.is_absolute():
        path = source_file.parent / path
    path = path.resolve()
    return path if path.exists() else None


def parse_markdown(path: Path, styles: dict, usable_width: float, *, keep_captioned_tables=False) -> list:
    lines = path.read_text(encoding="utf-8").splitlines()
    story: list = []
    paragraph: list[str] = []
    list_items: list[tuple[str, bool]] = []

    def flush_paragraph():
        if paragraph:
            joined = " ".join(part.strip() for part in paragraph if part.strip())
            if joined:
                story.append(Paragraph(inline_markup(joined), styles["body"]))
            paragraph.clear()

    def flush_list():
        if not list_items:
            return
        numbered = list_items[0][1]
        items = [
            ListItem(Paragraph(inline_markup(text), styles["body"]), leftIndent=5 * mm)
            for text, _ in list_items
        ]
        story.append(
            ListFlowable(
                items,
                bulletType="1" if numbered else "bullet",
                start="1",
                leftIndent=8 * mm,
                bulletFontName=styles["body"].fontName,
                bulletFontSize=styles["body"].fontSize,
                spaceAfter=3 * mm,
            )
        )
        list_items.clear()

    index = 0
    first_h1 = True
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped == "<!-- pagebreak -->":
            flush_paragraph()
            flush_list()
            story.append(PageBreak())
            index += 1
            continue

        if stripped.startswith("```"):
            flush_paragraph()
            flush_list()
            language = stripped[3:].strip()
            code_lines = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            label = f"[{language}]\n" if language else ""
            story.append(Preformatted(label + "\n".join(code_lines), styles["code"], maxLineLength=95))
            index += 1
            continue

        image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if image_match:
            flush_paragraph()
            flush_list()
            image_path = resolve_image(path, image_match.group(2))
            if image_path:
                img = Image(str(image_path))
                caption = image_match.group(1).strip()
                equation = caption.startswith('式（') and image_path.name.startswith('equation_')
                if equation:
                    img._restrictSize(min(usable_width, 78 * mm), 10 * mm)
                else:
                    img._restrictSize(usable_width, 175 * mm)
                block = [img]
                if caption:
                    block.append(Paragraph(inline_markup(caption), styles["caption"]))
                story.append(KeepTogether(block))
            else:
                story.append(Paragraph(f"[画像を読み込めません: {html.escape(image_match.group(2))}]", styles["quote"]))
            index += 1
            continue

        heading = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading:
            flush_paragraph()
            flush_list()
            level = len(heading.group(1))
            if level == 1 and not first_h1:
                story.append(PageBreak())
            first_h1 = False if level == 1 else first_h1
            p = Paragraph(inline_markup(heading.group(2)), styles[f"h{level}"])
            p.toc_level = level - 1
            story.append(p)
            index += 1
            continue

        if "|" in stripped and index + 1 < len(lines) and is_table_separator(lines[index + 1]):
            flush_paragraph()
            flush_list()
            before = index - 1
            while before >= 0 and not lines[before].strip():
                before -= 1
            has_caption = (before >= 0 and story and isinstance(story[-1], Paragraph)
                           and re.fullmatch(r"\*\*表[^*]+\*\*", lines[before].strip()))
            rows = [split_table_row(stripped)]
            index += 2
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                rows.append(split_table_row(lines[index]))
                index += 1
            column_count = max(len(row) for row in rows)
            rows = [row + [""] * (column_count - len(row)) for row in rows]
            cells = [
                [Paragraph(inline_markup(cell), styles["caption"]) for cell in row]
                for row in rows
            ]
            table = Table(cells, colWidths=[usable_width / column_count] * column_count, repeatRows=1, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                        ("FONTNAME", (0, 0), (-1, 0), styles["h4"].fontName),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#777777")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            if keep_captioned_tables and has_caption and table.wrap(usable_width, 0)[1] < 420:
                story.append(KeepTogether([story.pop(), table]))
            else:
                story.append(table)
            story.append(Spacer(1, 4 * mm))
            continue

        bullet = re.match(r"^[-*+]\s+(.+)$", stripped)
        numbered = re.match(r"^\d+[.)]\s+(.+)$", stripped)
        if bullet or numbered:
            flush_paragraph()
            is_numbered = numbered is not None
            text = (numbered or bullet).group(1)
            if list_items and list_items[0][1] != is_numbered:
                flush_list()
            list_items.append((text, is_numbered))
            index += 1
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            flush_list()
            story.append(Paragraph(inline_markup(stripped.lstrip("> ")), styles["quote"]))
            index += 1
            continue

        if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", stripped):
            flush_paragraph()
            flush_list()
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#777777"), spaceAfter=4 * mm))
            index += 1
            continue

        if not stripped:
            flush_paragraph()
            flush_list()
        else:
            paragraph.append(stripped)
        index += 1

    flush_paragraph()
    flush_list()
    return story


def title_page(config: dict, styles: dict) -> list:
    return [
        NextPageTemplate("body"),
        Spacer(1, 35 * mm),
        Paragraph(inline_markup(config.get("subtitle", "")), styles["title_meta"]),
        Spacer(1, 18 * mm),
        Paragraph(inline_markup(config.get("title", "")), styles["title"]),
        Spacer(1, 40 * mm),
        Paragraph(inline_markup(config.get("affiliation", "")), styles["title_meta"]),
        Paragraph(inline_markup(config.get("author", "")), styles["title_meta"]),
        Spacer(1, 12 * mm),
        Paragraph(f"指導教員: {inline_markup(config.get('supervisor', ''))}", styles["title_meta"]),
        Spacer(1, 24 * mm),
        Paragraph(inline_markup(config.get("date", "")), styles["title_meta"]),
        PageBreak(),
    ]


def load_settings(settings_path: Path) -> dict:
    if settings_path.suffix.lower() == ".py":
        spec = importlib.util.spec_from_file_location("md_pdf_user_settings", settings_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load settings file: {settings_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = getattr(module, "SETTINGS", None)
        if not isinstance(config, dict):
            raise TypeError(f"SETTINGS must be a dict: {settings_path}")
        return dict(config)
    return json.loads(settings_path.read_text(encoding="utf-8"))


def resolve_config_path(base_directory: Path, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = base_directory / path
    return path.resolve()


def collect_sources(settings_path: Path, config: dict) -> list[Path]:
    configured_files = config.get("input_files")
    if configured_files is not None:
        if not isinstance(configured_files, list) or not configured_files:
            raise ValueError("input_files must be a non-empty list")
        paths = [resolve_config_path(settings_path.parent, str(raw)) for raw in configured_files]
        duplicates = [str(path) for index, path in enumerate(paths) if path in paths[:index]]
        if duplicates:
            raise ValueError(f"Duplicate input file paths: {duplicates}")
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Input Markdown file not found:\n" + "\n".join(missing))
        invalid = [str(path) for path in paths if path.suffix.lower() not in {".md", ".markdown"}]
        if invalid:
            raise ValueError("Input file must be Markdown:\n" + "\n".join(invalid))
        return paths

    # 旧JSON設定との互換用。新しい設定ではinput_filesを推奨する。
    input_dir = resolve_config_path(settings_path.parent, config["input_directory"])
    excluded = set(config.get("exclude", []))
    paths = [p for p in input_dir.glob(config.get("input_pattern", "*.md")) if p.name not in excluded]
    paths.sort(key=lambda p: p.name.lower())
    if not paths:
        raise FileNotFoundError(f"No Markdown files found in {input_dir}")
    return paths


def build(settings_path: Path) -> Path:
    config = load_settings(settings_path)
    regular, bold = register_fonts(config)
    styles = build_styles(config, regular, bold)
    page_size = A4 if str(config.get("paper", "A4")).upper() == "A4" else LETTER
    margins = config.get("margin_mm", {})
    left = float(margins.get("left", 25)) * mm
    right = float(margins.get("right", 25)) * mm
    top = float(margins.get("top", 25)) * mm
    bottom = float(margins.get("bottom", 25)) * mm
    if "output_filename" in config:
        output_name = str(config["output_filename"]).strip()
        if not output_name:
            raise ValueError("output_filename must not be empty")
        if Path(output_name).name != output_name:
            raise ValueError("output_filename must be a file name only; use output_directory for its folder")
        if not output_name.lower().endswith(".pdf"):
            output_name += ".pdf"
        output_dir = resolve_config_path(settings_path.parent, config.get("output_directory", "."))
        output = output_dir / output_name
    else:
        output = resolve_config_path(settings_path.parent, config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)

    doc = ThesisDocTemplate(
        str(output),
        pagesize=page_size,
        leftMargin=left,
        rightMargin=right,
        topMargin=top,
        bottomMargin=bottom,
        title=config.get("title", ""),
        author=config.get("author", ""),
    )
    usable_width = page_size[0] - left - right
    frame = Frame(left, bottom, usable_width, page_size[1] - top - bottom, id="normal")

    def title_canvas(canvas, _doc):
        canvas.saveState()
        canvas.setTitle(config.get("title", ""))
        canvas.restoreState()

    def body_canvas(canvas, current_doc):
        canvas.saveState()
        canvas.setFont(regular, 8.5)
        header = config.get("title", "")
        canvas.drawString(left, page_size[1] - 14 * mm, header[:60])
        canvas.drawCentredString(page_size[0] / 2, 12 * mm, str(current_doc.page))
        canvas.setStrokeColor(colors.HexColor("#aaaaaa"))
        canvas.line(left, page_size[1] - 16 * mm, page_size[0] - right, page_size[1] - 16 * mm)
        canvas.restoreState()

    doc.addPageTemplates(
        [
            PageTemplate(id="title", frames=frame, onPage=title_canvas),
            PageTemplate(id="body", frames=frame, onPage=body_canvas),
        ]
    )

    story = title_page(config, styles)
    if config.get("show_toc", True):
        toc_title = Paragraph("目次", styles["h1"])
        toc_title.toc_level = None
        toc = TableOfContents()
        toc_scale = float(config.get("toc_leading_scale", 1.0))
        if not 0.8 <= toc_scale <= 1.4:
            raise ValueError("toc_leading_scale must be between 0.8 and 1.4")
        toc.levelStyles = [
            ParagraphStyle(name="TOC1", fontName=bold, fontSize=11, leading=18*toc_scale, leftIndent=0, firstLineIndent=0),
            ParagraphStyle(name="TOC2", fontName=regular, fontSize=9.5, leading=15*toc_scale, leftIndent=8 * mm, firstLineIndent=0),
            ParagraphStyle(name="TOC3", fontName=regular, fontSize=9, leading=14*toc_scale, leftIndent=16 * mm, firstLineIndent=0),
            ParagraphStyle(name="TOC4", fontName=regular, fontSize=8.5, leading=13*toc_scale, leftIndent=24 * mm, firstLineIndent=0),
        ]
        story.extend([toc_title, toc, PageBreak()])

    for source_index, source in enumerate(collect_sources(settings_path, config)):
        if source_index > 0:
            story.append(PageBreak())
        if config.get("show_source_filenames", False):
            story.append(Paragraph(f"Source: {html.escape(source.name)}", styles["caption"]))
        section_spacing = config.get("paragraph_spacing_mm_by_file", {}).get(source.name)
        section_styles = styles
        if section_spacing is not None:
            section_spacing = float(section_spacing)
            if not 1.0 <= section_spacing <= 10.0:
                raise ValueError("paragraph spacing override must be between 1 and 10 mm")
            section_styles = {**styles, "body": ParagraphStyle(
                f"BodySource{source_index}", parent=styles["body"], spaceAfter=section_spacing * mm)}
        story.extend(parse_markdown(source, section_styles, usable_width,
                                    keep_captioned_tables=config.get("keep_captioned_tables", False)))

    doc.multiBuild(story)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Combine Markdown chapters and build a Japanese thesis PDF.")
    parser.add_argument("--settings", required=True, type=Path)
    args = parser.parse_args()
    output = build(args.settings.resolve())
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
