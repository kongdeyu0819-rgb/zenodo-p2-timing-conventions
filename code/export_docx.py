# -*- coding: utf-8 -*-
"""P2：把 manuscript_P2.md 导出为 docx（World Development 投稿格式）。

支持：标题层级、加粗、markdown 管道表格（转为真实 Word 表格）、斜体参考文献、分隔线。
字体：Times New Roman；正文 12pt；表格 10pt。
"""
import re
from pathlib import Path
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

OUT = Path(r"D:\D\我的论文\新设计全球卫生\论文P2")
SRC = OUT / "manuscript_P2.md"
DST = OUT / "manuscript_P2.docx"


def clean_inline(s):
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"\*(.+?)\*", r"\1", s)
    # m2: 去掉代码跨度的反引号，避免 Word 中直接显示 `res_p2_xxx.csv`
    s = s.replace("`", "")
    return s.strip()


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def is_sep(line):
    return bool(re.fullmatch(r"\|?[\s:\-|]+\|?", line.strip()))


def add_table(doc, rows):
    ncols = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncols)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(rows):
        for ci in range(ncols):
            cell = t.cell(ri, ci)
            txt = clean_inline(row[ci]) if ci < len(row) else ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ri == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(txt)
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
            if ri == 0:
                r.bold = True
    doc.add_paragraph()


def main():
    lines = SRC.read_text(encoding="utf-8").split("\n")
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    n_tables = 0
    i = 0
    in_highlights = False
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        if ln.strip() == "**Highlights**":
            in_highlights = True
        elif in_highlights and ln.strip() == "---":
            in_highlights = False

        # 表格起始：当前行以 | 开头，且下一行是分隔行
        if ln.lstrip().startswith("|") and i + 1 < len(lines) and is_sep(lines[i + 1]):
            rows = [split_row(ln)]
            i += 2  # 跳过表头与分隔行
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            add_table(doc, rows)
            n_tables += 1
            continue

        if ln.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(clean_inline(ln[2:]))
            r.bold = True
            r.font.size = Pt(14)
        elif ln.startswith("## "):
            p = doc.add_paragraph()
            r = p.add_run(clean_inline(ln[3:]))
            r.bold = True
            r.font.size = Pt(13)
        elif ln.startswith("### "):
            p = doc.add_paragraph()
            r = p.add_run(clean_inline(ln[4:]))
            r.bold = True
            r.font.size = Pt(12)
        elif ln.strip() == "---":
            i += 1
            continue
        elif ln.startswith("- ") and in_highlights:
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(clean_inline(ln[2:]))
        else:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.add_run(clean_inline(ln))
        for r in p.runs:
            r.font.name = "Times New Roman"
        i += 1

    doc.save(DST)
    print(f"已导出：{DST}")
    print(f"段落数：{len(doc.paragraphs)}；实体表格数：{n_tables}")


if __name__ == "__main__":
    main()
