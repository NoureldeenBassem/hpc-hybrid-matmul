"""
report_lib.py - formatting helpers for the technical report (python-docx).

Implements the formatting rules of the project description:
  * Calibri everywhere; main titles 14 pt bold, subtitles 12 pt bold,
    body 12 pt, captions 10 pt
  * 12 pt before / 6 pt after every paragraph, 1.5 line spacing,
    justified paragraphs that start with a tab (first-line indent)
  * numbered sections, no colon after titles
  * figures centred, numbered, caption BELOW the figure
  * tables centred, numbered, title ABOVE the table
  * page numbers on every page except the cover page
"""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Calibri"


def _set_font(style_or_run, size, bold=False, italic=False):
    f = style_or_run.font
    f.name = FONT
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = RGBColor(0, 0, 0)
    el = style_or_run.element if hasattr(style_or_run, "element") else style_or_run._element
    rpr = el.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), FONT)


def _spacing(pf, before=12, after=6, line=1.5):
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = line


def _field(paragraph, instr):
    """insert a Word field (PAGE, TOC, ...) into a paragraph"""
    run = paragraph.add_run()
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin")
    t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve"); t.text = instr
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate")
    r2 = OxmlElement("w:t"); r2.text = "1" if "PAGE" in instr else "Right-click to update the table of contents."
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
    run._r.append(b); run._r.append(t); run._r.append(s); run._r.append(r2); run._r.append(e)
    return run


class Report:
    def __init__(self):
        self.doc = Document()
        self.fig_no = 0
        self.tab_no = 0
        self.h1_no = 0
        self.h2_no = 0
        self.h3_no = 0
        d = self.doc
        sec = d.sections[0]
        sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
        sec.left_margin = sec.right_margin = Cm(2.3)
        sec.top_margin = sec.bottom_margin = Cm(2.2)

        st = d.styles["Normal"]
        _set_font(st, 12)
        _spacing(st.paragraph_format)
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

        for name, size in (("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 12)):
            h = d.styles[name]
            _set_font(h, size, bold=True, italic=False)
            _spacing(h.paragraph_format, 12, 6, 1.5)
            h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            h.paragraph_format.keep_with_next = True
            h.paragraph_format.first_line_indent = Cm(0)

        cap = d.styles["Caption"]
        _set_font(cap, 10, bold=False, italic=False)
        _spacing(cap.paragraph_format, 6, 6, 1.0)
        cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ------------------------------------------------------------ cover page
    def cover(self, lines_top, title, subtitle, members, bottom):
        d = self.doc
        for txt, size, bold in lines_top:
            p = d.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _spacing(p.paragraph_format, 0, 4, 1.15)
            r = p.add_run(txt); _set_font(r, size, bold)
        for _ in range(2):
            d.add_paragraph().paragraph_format.space_before = Pt(0)
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(title); _set_font(r, 20, True)
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(subtitle); _set_font(r, 14, False)
        for _ in range(1):
            d.add_paragraph()
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run("Prepared by"); _set_font(r, 12, True)
        t = d.add_table(rows=len(members) + 1, cols=2)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(("Student name", "Student ID")):
            c = t.cell(0, j); c.text = ""
            rr = c.paragraphs[0].add_run(h); _set_font(rr, 12, True)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            _shade(c, "D9E2F3")
        for i, (nm, sid) in enumerate(members, start=1):
            for j, v in enumerate((nm, sid)):
                c = t.cell(i, j); c.text = ""
                rr = c.paragraphs[0].add_run(v); _set_font(rr, 12)
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for row in t.rows:
            row.cells[0].width = Cm(8); row.cells[1].width = Cm(4)
            for c in row.cells:
                for pp in c.paragraphs:
                    _spacing(pp.paragraph_format, 3, 3, 1.0)
        for _ in range(1):
            d.add_paragraph()
        for txt in bottom:
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _spacing(p.paragraph_format, 0, 4, 1.15)
            r = p.add_run(txt); _set_font(r, 12)
        # new section: page numbers start at 1 on the page after the cover
        new = d.add_section(WD_SECTION.NEW_PAGE)
        new.footer.is_linked_to_previous = False
        fp = new.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _field(fp, "PAGE")
        for r in fp.runs:
            _set_font(r, 10)
        pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1")
        new._sectPr.append(pg)
        d.sections[0].footer.is_linked_to_previous = False
        for p in d.sections[0].footer.paragraphs:
            p.text = ""

    def toc(self, title="Table of Contents"):
        p = self.doc.add_paragraph()
        r = p.add_run(title); _set_font(r, 14, True)
        p.paragraph_format.first_line_indent = Cm(0)
        tp = self.doc.add_paragraph()
        tp.paragraph_format.first_line_indent = Cm(0)
        _field(tp, 'TOC \\o "1-2" \\h \\z \\u')
        self.page_break()

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ------------------------------------------------------------ headings
    def h1(self, text):
        self.h1_no += 1; self.h2_no = 0; self.h3_no = 0
        return self.doc.add_heading(f"{self.h1_no}. {text}", level=1)

    def h2(self, text):
        self.h2_no += 1; self.h3_no = 0
        return self.doc.add_heading(f"{self.h1_no}.{self.h2_no} {text}", level=2)

    def h3(self, text):
        self.h3_no += 1
        return self.doc.add_heading(f"{self.h1_no}.{self.h2_no}.{self.h3_no} {text}", level=3)

    # ------------------------------------------------------------ paragraphs
    def para(self, text, indent=True):
        """paragraph; **bold** and `code` spans are supported"""
        p = self.doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(1.27) if indent else Cm(0)
        self._rich(p, text)
        return p

    def _rich(self, p, text):
        import re
        for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
            if not part:
                continue
            if part.startswith("**"):
                r = p.add_run(part[2:-2]); _set_font(r, 12, True)
            elif part.startswith("`"):
                r = p.add_run(part[1:-1]); _set_font(r, 11); r.font.name = "Consolas"
                r._element.rPr.rFonts.set(qn("w:ascii"), "Consolas"); r._element.rPr.rFonts.set(qn("w:hAnsi"), "Consolas")
            else:
                r = p.add_run(part); _set_font(r, 12)

    def bullets(self, items):
        for it in items:
            p = self.doc.add_paragraph(style="List Bullet")
            _spacing(p.paragraph_format, 0, 3, 1.5)
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            self._rich(p, it)

    def equation(self, text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _spacing(p.paragraph_format, 6, 6, 1.5)
        r = p.add_run(text); _set_font(r, 12, italic=True)
        r.font.name = "Cambria Math"
        r._element.rPr.rFonts.set(qn("w:ascii"), "Cambria Math"); r._element.rPr.rFonts.set(qn("w:hAnsi"), "Cambria Math")

    def code(self, text):
        p = self.doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(0.8)
        _spacing(p.paragraph_format, 6, 6, 1.0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for i, line in enumerate(text.strip("\n").split("\n")):
            r = p.add_run(line); _set_font(r, 9.5); r.font.name = "Consolas"
            r._element.rPr.rFonts.set(qn("w:ascii"), "Consolas"); r._element.rPr.rFonts.set(qn("w:hAnsi"), "Consolas")
            if i < len(text.strip("\n").split("\n")) - 1:
                r.add_break()
        _shade_par(p, "F2F2F2")

    # ------------------------------------------------------------ figures / tables
    def figure(self, path, caption, width_cm=15.5):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.keep_with_next = True
        _spacing(p.paragraph_format, 6, 0, 1.0)
        p.add_run().add_picture(path, width=Cm(width_cm))
        self.fig_no += 1
        c = self.doc.add_paragraph(style="Caption")
        r = c.add_run(f"Figure {self.fig_no}. {caption}"); _set_font(r, 10)
        return self.fig_no

    def next_fig(self):
        return self.fig_no + 1

    def next_tab(self):
        return self.tab_no + 1

    def table(self, header, rows, title, col_widths=None, font=10):
        self.tab_no += 1
        c = self.doc.add_paragraph(style="Caption")
        c.paragraph_format.keep_with_next = True
        r = c.add_run(f"Table {self.tab_no}. {title}"); _set_font(r, 10)
        t = self.doc.add_table(rows=len(rows) + 1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(header):
            cell = t.cell(0, j); cell.text = ""
            rr = cell.paragraphs[0].add_run(str(h)); _set_font(rr, font, True)
            _shade(cell, "D9E2F3")
        for i, row in enumerate(rows, start=1):
            for j, v in enumerate(row):
                cell = t.cell(i, j); cell.text = ""
                rr = cell.paragraphs[0].add_run(str(v)); _set_font(rr, font)
        last = len(t.rows) - 1
        for ri, row in enumerate(t.rows):
            # keep the whole table (and its title) on one page: rows never split,
            # and every row except the last is kept with the next one
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            for j, cell in enumerate(row.cells):
                if col_widths:
                    cell.width = Cm(col_widths[j])
                for pp in cell.paragraphs:
                    pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    pp.paragraph_format.first_line_indent = Cm(0)
                    pp.paragraph_format.keep_with_next = ri < last
                    _spacing(pp.paragraph_format, 1, 1, 1.0)
        # small gap after the table
        sp = self.doc.add_paragraph(); _spacing(sp.paragraph_format, 0, 0, 1.0)
        sp.paragraph_format.first_line_indent = Cm(0)
        for rr in sp.runs:
            _set_font(rr, 4)
        return self.tab_no

    def save(self, path):
        self.doc.save(path)


def _shade(cell, hex_fill):
    tcPr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _shade_par(p, hex_fill):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    pPr.append(shd)
