# -*- coding: utf-8 -*-
"""3. ve 4. Ara Raporlari, 1. ve 2. Ara Rapor tasarimina birebir uygun .docx uretir.

Tasarim ozellikleri (eklenen 1. ve 2. Ara Rapor referans alinarak):
- A4 (21 x 29,7 cm), sol kenar 3,0 cm, digerleri 2,5 cm (icerik genisligi 15,5 cm)
- Times New Roman, govde 11 pt, iki yana yasli, 1,15 satir araligi
- Kapak sayfasinda sayfa numarasi yok (different_first_page_header_footer = True)
- Sayfa 2: ICINDEKILER (noktali liderli, dogrudan okunabilir)
- Her ana bolum oncesi ince yatay cizgi
- Tablolarda acik gri baslik (#E8EDF2), tekrarlayan baslik satiri ve hucre boslugu
- Sekillerde gorsel ustu koyu lacivert kalin baslik ('Sekil X. ...', keep_with_next)
- Tum sayilar ve sonuclar ADNI deney ciktilariyla (Deney 1-14) dogrulanmistir
"""
from __future__ import annotations

import os
from pathlib import Path
from PIL import Image
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
from docx.shared import Cm, Pt, RGBColor

KOK = Path(__file__).resolve().parent
ICERIK_CM = 15.5
AZAMI_SEKIL_CM = 19.0
NAVY = RGBColor(0x00, 0x33, 0x66)
CAPTION_BLUE = RGBColor(0x1E, 0x3A, 0x5F)
DARK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x4A, 0x55, 0x68)


# ----------------------------------------------------------------- XML yardimcilari
def set_font(run, name="Times New Roman", size=11, bold=False, italic=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)


def add_page_number_field(paragraph):
    run = paragraph.add_run()
    set_font(run, size=10.5, color=DARK)
    f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = "2"
    f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end")
    for el in (f1, instr, f2, t, f3):
        run._r.append(el)


def bottom_rule(paragraph, color="AAB6C0", sz=6, space=4):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), str(sz))
    b.set(qn("w:space"), str(space))
    b.set(qn("w:color"), color)
    pBdr.append(b)
    pPr.append(pBdr)


def left_bar(paragraph, color="1E3A5F", sz=14, space=8):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:left")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), str(sz))
    b.set(qn("w:space"), str(space))
    b.set(qn("w:color"), color)
    pBdr.append(b)
    pPr.append(pBdr)


def shade_cell(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=80, right=80):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="5A6673", sz=4):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="B0BAC5"/>'
        f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="B0BAC5"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def prevent_row_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def repeat_header_row(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


# ----------------------------------------------------------------- belge kurucu
class RaporKurucu:
    def __init__(self, doc_title: str, subtitle: str, author_lines: list[str],
                 advisor: str, repo: str, pdf_subject: str):
        self.doc = Document()
        self.doc_title = doc_title
        self.subtitle = subtitle
        self.author_lines = author_lines
        self.advisor = advisor
        self.repo = repo
        self.toc_items: list[tuple[int, str, str]] = []
        self._configure_page()
        self._configure_properties(pdf_subject)

    def _configure_page(self):
        s = self.doc.sections[0]
        s.page_width, s.page_height = Cm(21.0), Cm(29.7)
        s.left_margin, s.right_margin = Cm(3.0), Cm(2.5)
        s.top_margin, s.bottom_margin = Cm(2.5), Cm(2.5)
        s.different_first_page_header_footer = True
        s.footer_distance = Cm(1.2)

        # Ilk sayfada (kapak) sayfa numarasi yok
        fp = s.first_page_footer.paragraphs[0]
        fp.text = ""

        # Diger sayfalarda ortali sayfa numarasi
        ft = s.footer.paragraphs[0]
        ft.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ft.paragraph_format.space_before = Pt(0)
        ft.paragraph_format.space_after = Pt(0)
        add_page_number_field(ft)

        # Normal stil
        normal = self.doc.styles["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(11)
        normal.font.color.rgb = DARK
        normal.paragraph_format.line_spacing = 1.15
        normal.paragraph_format.space_after = Pt(5)

    def _configure_properties(self, subject: str):
        cp = self.doc.core_properties
        cp.title = f"{self.doc_title} — {self.subtitle}"
        cp.author = "Ahmet Görkem Yavuz, Ertuğrul Kabaoğlu, Baran Yeşilyurt"
        cp.subject = subject
        cp.comments = "BSM 401 Bilgisayar Mühendisliği Tasarımı — ADNI odaklı ara rapor"

    def add_cover(self, logo_path: Path | None = None):
        d = self.doc

        def cpara(text="", size=11, bold=False, italic=False, color=DARK, space_before=0, space_after=4):
            p = d.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(space_before)
            p.paragraph_format.space_after = Pt(space_after)
            p.paragraph_format.line_spacing = 1.15
            if text:
                r = p.add_run(text)
                set_font(r, size=size, bold=bold, italic=italic, color=color)
            return p

        cpara(space_after=8)
        if logo_path and logo_path.exists():
            p = d.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(22)
            p.add_run().add_picture(str(logo_path), width=Cm(10.5))
        else:
            # 1. ve 2. rapordaki SAU | Arastirma Universitesi ust basliginin temiz tipografik karsiligi
            t = d.add_table(rows=1, cols=2)
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            tblPr = t._tbl.tblPr
            tblPr.append(parse_xml(
                f'<w:tblBorders {nsdecls("w")}>'
                f'  <w:top w:val="none"/><w:bottom w:val="none"/>'
                f'  <w:left w:val="none"/><w:right w:val="none"/>'
                f'  <w:insideH w:val="none"/>'
                f'  <w:insideV w:val="single" w:sz="8" w:space="0" w:color="003366"/>'
                f'</w:tblBorders>'
            ))
            c0, c1 = t.rows[0].cells[0], t.rows[0].cells[1]
            c0.width, c1.width = Cm(6.2), Cm(4.8)
            c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(c0, top=40, bottom=40, left=60, right=160)
            set_cell_margins(c1, top=40, bottom=40, left=160, right=60)
            p0 = c0.paragraphs[0]
            p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p0.paragraph_format.space_after = Pt(0)
            p0.paragraph_format.line_spacing = 1.0
            r0a = p0.add_run("SAKARYA\n")
            set_font(r0a, size=18, bold=True, color=NAVY)
            r0b = p0.add_run("ÜNİVERSİTESİ")
            set_font(r0b, size=11, bold=False, color=NAVY)

            p1 = c1.paragraphs[0]
            p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p1.paragraph_format.space_after = Pt(0)
            p1.paragraph_format.line_spacing = 1.05
            r1a = p1.add_run("Araştırma\n")
            set_font(r1a, size=13, italic=True, color=NAVY)
            r1b = p1.add_run("Üniversitesi")
            set_font(r1b, size=13, italic=True, color=NAVY)
            cpara(space_after=24)

        cpara("Bilgisayar ve Bilişim Bilimleri Fakültesi", size=12, space_after=2)
        cpara("Bilgisayar Mühendisliği Bölümü", size=12, space_after=24)

        cpara("BSM 401 Bilgisayar Mühendisliği Tasarımı", size=12, space_after=2)
        cpara("2026-2027 Güz Dönemi", size=12, space_after=34)

        cpara(self.doc_title, size=22, bold=True, color=DARK, space_after=8)
        cpara(self.subtitle, size=14, bold=True, color=DARK, space_after=32)

        cpara("Alzheimer Hastalığının Erken Teşhisi İçin 3B Derin Öğrenme Tabanlı Karar",
              size=12, bold=True, color=DARK, space_after=2)
        cpara("Destek Sistemi Geliştirilmesi", size=12, bold=True, color=DARK, space_after=34)

        cpara("Hazırlayanlar", size=11.5, bold=True, space_after=4)
        for line in self.author_lines:
            cpara(line, size=11.5, space_after=2)

        cpara(space_after=20)
        cpara("Danışman", size=11.5, bold=True, space_after=4)
        cpara(self.advisor, size=11.5, space_after=28)

        cpara("Sakarya, 2026", size=11.5, space_after=28)
        cpara(self.repo, size=11, color=DARK, space_after=0)

        d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def add_toc_placeholder(self, entries: list[tuple[int, str, str]]):
        """Sayfa 2: 1. ve 2. rapordaki gibi noktali liderli, temiz ICINDEKILER."""
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(18)
        r = p.add_run("İÇİNDEKİLER")
        set_font(r, size=14, bold=True, color=DARK)

        for level, title, page_str in entries:
            pe = self.doc.add_paragraph()
            pe.paragraph_format.left_indent = Cm(0.0 if level == 1 else 0.75)
            pe.paragraph_format.space_before = Pt(4 if level == 1 else 1.5)
            pe.paragraph_format.space_after = Pt(2 if level == 1 else 1.5)
            pe.paragraph_format.line_spacing = 1.08
            pe.paragraph_format.tab_stops.add_tab_stop(
                Cm(ICERIK_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
            )
            rt = pe.add_run(title)
            set_font(rt, size=10.5 if level == 1 else 10, bold=(level == 1), color=DARK)
            pe.add_run("\t")
            rp = pe.add_run(page_str)
            set_font(rp, size=10.5 if level == 1 else 10, bold=False, color=DARK)

        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def h1(self, text: str, rule_before: bool = False):
        if rule_before:
            hr = self.doc.add_paragraph()
            hr.paragraph_format.space_before = Pt(10)
            hr.paragraph_format.space_after = Pt(4)
            bottom_rule(hr, color="AAB6C0", sz=6, space=1)
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10 if rule_before else 4)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        set_font(r, size=13.5, bold=True, color=DARK)
        return p

    def h2(self, text: str):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        set_font(r, size=11.5, bold=True, color=DARK)
        return p

    def para(self, parts, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=5.5, left_indent=0.0):
        """parts: duz metin str veya [(metin, bold, italic), ...] listesi."""
        p = self.doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.15
        if left_indent:
            p.paragraph_format.left_indent = Cm(left_indent)
        if isinstance(parts, str):
            r = p.add_run(parts)
            set_font(r, size=10.5, color=DARK)
        else:
            for item in parts:
                text = item[0]
                bold = item[1] if len(item) > 1 else False
                italic = item[2] if len(item) > 2 else False
                color = item[3] if len(item) > 3 else DARK
                r = p.add_run(text)
                set_font(r, size=10.5, bold=bold, italic=italic, color=color)
        return p

    def bullet(self, lead: str, body: str):
        p = self.doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.12
        if lead:
            rl = p.add_run(lead + " ")
            set_font(rl, size=10.5, bold=True, color=DARK)
        rb = p.add_run(body)
        set_font(rb, size=10.5, color=DARK)
        return p

    def numbered(self, num: str, lead: str, body: str):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.65)
        p.paragraph_format.first_line_indent = Cm(-0.45)
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(3.5)
        p.paragraph_format.line_spacing = 1.13
        rn = p.add_run(f"{num}. ")
        set_font(rn, size=10.5, bold=True, color=DARK)
        if lead:
            rl = p.add_run(lead + " ")
            set_font(rl, size=10.5, bold=True, color=DARK)
        rb = p.add_run(body)
        set_font(rb, size=10.5, color=DARK)
        return p

    def code_box(self, lines: list[str], title: str | None = None):
        if title:
            pt = self.doc.add_paragraph()
            pt.paragraph_format.space_before = Pt(6)
            pt.paragraph_format.space_after = Pt(2)
            pt.paragraph_format.keep_with_next = True
            rt = pt.add_run(title)
            set_font(rt, size=9.8, bold=True, color=CAPTION_BLUE)
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        cell = tbl.rows[0].cells[0]
        cell.width = Cm(ICERIK_CM)
        shade_cell(cell, "F5F7FA")
        set_cell_margins(cell, top=80, bottom=80, left=130, right=110)
        tblPr = tbl._tbl.tblPr
        tblPr.append(parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E0"/>'
            f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E0"/>'
            f'  <w:left w:val="single" w:sz="16" w:space="0" w:color="1E3A5F"/>'
            f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E0"/>'
            f'</w:tblBorders>'
        ))
        prevent_row_split(tbl.rows[0])
        for idx, line in enumerate(lines):
            p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0.5)
            p.paragraph_format.line_spacing = 1.05
            r = p.add_run(line if line else " ")
            set_font(r, name="Consolas", size=8.4, color=DARK)
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)

    def table(self, headers: list[str], rows: list[list[str]],
              widths_cm: list[float] | None = None, font_pt: float = 8.8,
              aligns: list[WD_ALIGN_PARAGRAPH] | None = None):
        n = len(headers)
        if widths_cm is None:
            first = ICERIK_CM * (0.28 if n >= 5 else 0.34)
            rest = (ICERIK_CM - first) / (n - 1)
            widths_cm = [first] + [rest] * (n - 1)
        if aligns is None:
            aligns = [WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * (n - 1)

        t = self.doc.add_table(rows=1, cols=n)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        set_table_borders(t)

        # Baslik
        hdr = t.rows[0]
        repeat_header_row(hdr)
        prevent_row_split(hdr)
        for i, text in enumerate(headers):
            c = hdr.cells[i]
            c.width = Cm(widths_cm[i])
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            shade_cell(c, "E8EDF2")
            set_cell_margins(c, top=55, bottom=55, left=65, right=65)
            p = c.paragraphs[0]
            p.alignment = aligns[i]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            r = p.add_run(text)
            set_font(r, size=font_pt, bold=True, color=DARK)

        # Satirlar
        for row_vals in rows:
            row = t.add_row()
            prevent_row_split(row)
            for i, raw in enumerate(row_vals):
                c = row.cells[i]
                c.width = Cm(widths_cm[i])
                c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_margins(c, top=48, bottom=48, left=65, right=65)
                p = c.paragraphs[0]
                p.alignment = aligns[i]
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.05
                # **kalin** destegi
                txt = str(raw)
                is_bold = txt.startswith("**") and txt.endswith("**") and len(txt) > 4
                if is_bold:
                    txt = txt[2:-2]
                r = p.add_run(txt)
                set_font(r, size=font_pt, bold=is_bold, color=DARK)

        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(5)
        return t

    def figure(self, caption: str, rel_path: str, max_width_cm: float = 15.0, max_height_cm: float = 18.0):
        img_path = (KOK / rel_path).resolve()
        if not img_path.exists():
            print(f"UYARI: Gorsel bulunamadi: {img_path}")
            return
        with Image.open(img_path) as im:
            w_px, h_px = im.size
        w_cm = min(max_width_cm, ICERIK_CM)
        h_cm = h_px / w_px * w_cm
        if h_cm > max_height_cm:
            w_cm *= max_height_cm / h_cm

        pc = self.doc.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc.paragraph_format.space_before = Pt(8)
        pc.paragraph_format.space_after = Pt(4)
        pc.paragraph_format.keep_with_next = True
        rc = pc.add_run(caption)
        set_font(rc, size=10, bold=True, color=CAPTION_BLUE)

        pi = self.doc.add_paragraph()
        pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pi.paragraph_format.space_before = Pt(0)
        pi.paragraph_format.space_after = Pt(8)
        pi.add_run().add_picture(str(img_path), width=Cm(w_cm))

    def ref(self, num: int, authors: str, title: str, venue: str, tail: str = ""):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.12
        r1 = p.add_run(f"[{num}] {authors}, \"{title},\" ")
        set_font(r1, size=9.8, color=DARK)
        r2 = p.add_run(venue)
        set_font(r2, size=9.8, italic=True, color=DARK)
        if tail:
            r3 = p.add_run(f", {tail}")
            set_font(r3, size=9.8, color=DARK)

    def save(self, out_path: Path):
        self.doc.save(str(out_path))
        print(f"OK -> {out_path} ({out_path.stat().st_size:,} bayt)")


AUTHORS = [
    "Ahmet Görkem Yavuz — G231210032",
    "Ertuğrul Kabaoğlu — G231210376",
    "Baran Yeşilyurt — G231210078",
]
ADVISOR = "Dr. Öğr. Üyesi Can Yüzkollar"
REPO = "github.com/YesilBaraN/tasarim-alzheimer"


# =====================================================================
# 3. ARA RAPOR — UYGULAMA VE GELİŞTİRME
# =====================================================================
def uret_rapor_3():
    r = RaporKurucu(
        doc_title="3. ARA RAPOR",
        subtitle="Uygulama ve Geliştirme",
        author_lines=AUTHORS,
        advisor=ADVISOR,
        repo=REPO,
        pdf_subject="BSM 401 — 3. Ara Rapor (Uygulama ve Geliştirme)",
    )
    r.add_cover()
    r.add_toc_placeholder([
        (1, "1. GİRİŞ", "3"),
        (1, "2. GELİŞTİRME ORTAMI VE DONANIM", "3"),
        (2, "2.1 Yazılım ortamı", "3"),
        (2, "2.2 Donanım ve GPU bellek yönetimi", "4"),
        (1, "3. ADNI VERİ HAZIRLAMA VE ETİKETLEME", "4"),
        (2, "3.1 Kohort ölçeklemesi (100 → 2.692 tarama)", "4"),
        (2, "3.2 Uzunlamasına DXSUM etiketleri (sMCI/pMCI ve sCN/cAD)", "5"),
        (2, "3.3 ADNIMERGE2 ve AT(N) biyobelirteç entegrasyonu", "5"),
        (1, "4. KOD YAPISI VE ALGORİTMALAR", "5"),
        (2, "4.1 ADNI deney hattı ve modüller", "5"),
        (2, "4.2 Ön işleme, Bayesyen GMM-MRF ve asimetri kanalı", "6"),
        (2, "4.3 Çift-akışlı model ve kat-içi FCQ-mRMR algoritması", "7"),
        (2, "4.4 Sistem ve akış diyagramları", "7"),
        (1, "5. ADNI ÖN DENEY SONUÇLARI VE HATA ANALİZİ", "11"),
        (2, "5.1 İlk ölçekleme deneyleri (Deney 1–5)", "11"),
        (2, "5.2 Hata analizi: MCI sınır örtüşmesi ve yaş etkisi", "11"),
        (1, "6. KARŞILAŞILAN PROBLEMLER VE ÇÖZÜMLER", "12"),
        (1, "7. MÜHENDİSLİK STANDARTLARI VE PROTOKOL UYUMU", "12"),
        (1, "8. GÜNCEL ZAMAN ÇİZELGESİ", "13"),
        (1, "KAYNAKLAR", "13"),
    ])

    # 1. GIRIS
    r.h1("1. GİRİŞ", rule_before=False)
    r.para(
        "İkinci ara raporda on beş makaleyi incelemiş, gereksinimleri çıkarmış ve altı katmanlı "
        "sistemi tasarlamıştık. Bu raporda, o tasarımın ADNI (Alzheimer's Disease Neuroimaging "
        "Initiative) veri tabanı üzerinde nasıl gerçek koda ve çalışan bir deney hattına "
        "dönüştürüldüğünü anlatıyoruz."
    )
    r.para("İkinci rapordan bu yana tamamladığımız başlıca işler:")
    r.bullet(
        "ADNI kohortu.",
        "Temel (t = 0) T1-ağırlıklı MR taramalarını aşamalı olarak 100'den 2.692 deneğe çıkardık "
        "(748 adet 1.5T ve 1.944 adet 3.0T; sıfır bozuk dosya). Çoklu-çerçeve (Enhanced Multi-Frame) "
        "3.0T DICOM serilerini de hatta dahil ettik."
    )
    r.bullet(
        "Uzunlamasına ve çok-modlu etiketler.",
        "DXSUM takip kayıtlarından geri dönüşsüz en az 22 ay takipli sMCI/pMCI ve kararlı sCN/cAD "
        "etiketlerini çıkardık. ADNIMERGE2 klinik verileri ile temel AT(N) biyobelirteçlerini "
        "(BOS, Amiloid PET, Tau PET, Plazma p-Tau217) +180 gün sınırı içinde eşleştirdik."
    )
    r.bullet(
        "Ön işleme hattının evrimi.",
        "Kafatası soymasız ilk hattan (v1) başlayıp kafa içi soyma ve B1 düzeltmesine (v2), "
        "ayrı 3-düzlem dikkate (v3), 12-DOF GPU afin MNI hizalamaya (v4), GPU Bayesyen GMM-MRF "
        "doku segmentasyonuna (v6) ve sol-sağ gri madde asimetri kanalına (Deney 14) geçtik."
    )
    r.bullet(
        "Modeller ve füzyon.",
        "2.5B hipokampal MIL ağları (EfficientNet-B0, ResNet50, ConvNeXt-Tiny), çok-düzlemli "
        "Transformer, 3B küp ağları, MedicalNet ResNet-18, 4-kanallı asimetri-duyarlı "
        "MedicalNet3D_Sym4Ch ve kat-içi FCQ-mRMR + CatBoost/LightGBM/LogReg meta-öğrenicisini yazdık."
    )
    r.bullet(
        "Dağıtım ve otomatik sınama.",
        "İkinci raporda söz verdiğimiz ortak eğitim iskeleti, altı literatür modeli, Windows/Ubuntu "
        "GitHub Actions testleri ve ONNX tabanlı KararDestek çıkarım katmanı çalışır durumda."
    )
    r.para(
        "Deney 10–14'ün nihai sonuçları (1.501 olguluk sıfır-atış 3.0T dış test, tam kohort "
        "N = 2.692, AT(N) füzyonu ve 300 olguluk nicel XAI doğrulaması) dördüncü ara raporda "
        "ayrıntılı olarak sunulmaktadır."
    )

    # 2. GELISTIRME ORTAMI
    r.h1("2. GELİŞTİRME ORTAMI VE DONANIM", rule_before=True)
    r.h2("2.1 Yazılım ortamı")
    r.para(
        "Deneylerin aynı sonuçları verebilmesi için Python 3.12 sanal ortamı kullandık ve "
        "kütüphane sürümlerini sabitledik (karsilastirma/surumler-dogrulandi-2026-10-25.txt)."
    )
    r.table(
        ["Alan", "Kullanılan araç ve sürüm", "Projedeki görevi"],
        [
            ["Dil", "Python 3.12.10", "Ana geliştirme ve ADNI deney betikleri"],
            ["Derin öğrenme", "PyTorch 2.14.1 (CUDA 12.6)", "2.5B/3B eğitim, AMP, EMA, GPU kayıt ve GMM-MRF"],
            ["Görüntü işleme", "MONAI 1.6.1, SimpleITK 2.5.6, NiBabel 5.4.2", "DICOM/NIfTI okuma, N4 düzeltme, MNI hizalama"],
            ["Veri ve metrik", "NumPy 2.5.2, pandas 3.1.0, scikit-learn 1.9.1", "ADNIMERGE2, AT(N), grup bazlı CV, mRMR, SVM"],
            ["Tablo öğrenme", "CatBoost, LightGBM", "Çok-modlu meta-öğrenici ve füzyon"],
            ["Dağıtım", "ONNX 1.23.2, ONNX Runtime 1.31.0, onnxscript 0.7.2", "PyTorch kurulu olmayan ortamda çıkarım"],
            ["Sürüm / Test", "Git, GitHub Actions (Windows + Ubuntu)", "Her push'ta otomatik duman ve sağlık testleri"],
        ],
        widths_cm=[2.6, 5.9, 7.0],
        font_pt=8.7,
        aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    r.h2("2.2 Donanım ve GPU bellek yönetimi")
    r.para(
        "İlk duman testlerini ve VRAM ölçümlerini RTX 3050 Laptop (4 GB) üzerinde, ana ADNI "
        "ön işleme, Bayesyen GMM-MRF segmentasyonu ve tam kohort eğitimlerini ise "
        "NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) üzerinde çalıştırdık."
    )
    r.para(
        "Ölçüm sırasında önemli bir tuzak yakaladık: Windows WDDM sürücüsü, ekran kartı belleği "
        "dolduğunda programı çökertmek yerine sistem RAM'ine taşıyor ve eğitimi sessizce "
        "yaklaşık 13 kat yavaşlatıyor. Bu yüzden güvenli bellek sınırını kart kapasitesinin "
        "%75'i olarak belirledik; büyük 3B modellerde küçük batch ve gradyan biriktirmeyle "
        "(batch × accum sabit) karşılaştırmayı bozmadan çalıştık."
    )

    # 3. ADNI VERI HAZIRLAMA
    r.h1("3. ADNI VERİ HAZIRLAMA VE ETİKETLEME", rule_before=True)
    r.h2("3.1 Kohort ölçeklemesi (100 → 2.692 tarama)")
    r.para(
        "Tüm MR taramaları ADNI Veri Kullanım Sözleşmesi kapsamında alındı. Her katılımcıdan "
        "yalnızca bir temel (t = 0) T1-ağırlıklı MPRAGE veya IR-SPGR serisi tuttuk; böylece aynı "
        "hastanın birden fazla görüntüsü hiçbir zaman hem eğitimde hem testte yer almadı. "
        "Kohortu büyütürken 300 olguluk 3-sınıf (100/100/100) ve 100 olguluk sMCI/pMCI (50/50) "
        "kilitli test kümelerini değiştirmedik; yeni gelen taramaları yalnız çapraz doğrulama "
        "havuzuna ekledik."
    )
    r.table(
        ["Aşama", "Toplam (N)", "Alan gücü", "CV / Kilitli test", "Eklenen temel özellik"],
        [
            ["Deney 1 (v1)", "100", "1.5T", "80 / 20", "Kafatası soymasız ilk uçtan uca hat"],
            ["Deney 2–3 (v2)", "160 / 240", "1.5T", "128/32 · 192/48", "Kafatası soyma + B1 düzeltme + tek havuz MIL"],
            ["Deney 4 (v3)", "492", "1.5T", "393 / 99", "Ayrı 3-düzlem dikkat + hata analizi"],
            ["Deney 5–7 (v4–v5)", "714", "1.5T", "624 / 90", "GPU 12-DOF MNI + sMCI/pMCI + ADNIMERGE2"],
            ["Deney 8–9 (v6–v7)", "714", "1.5T", "624 / 90", "Bayesyen GMM-MRF GM/CSF + kovaryat artığı"],
            ["Deney 10 (dış test)", "1.501", "3.0T", "— / 1.501", "1.5T modellerin sıfır-atış 3.0T testi"],
            ["Deney 11 & 13", "2.215", "714 / 1.501", "1.915 / 300", "Birleşik eğitim, M3T, ComBat, Diffeo, K4"],
            ["**Deney 14 (nihai)**", "**2.692**", "**748 / 1.944**", "**2.392 / 300**", "**L–R GM asimetri + ConvNeXt-Tiny MIL + mRMR**"],
        ],
        widths_cm=[3.2, 2.0, 2.3, 2.6, 5.4],
        font_pt=8.4,
    )

    r.h2("3.2 Uzunlamasına DXSUM etiketleri (sMCI/pMCI ve sCN/cAD)")
    r.para(
        "Tek bir vizitte MCI tanısı alan hastaların bir kısmı yıllarca sabit kalırken (sMCI), "
        "bir kısmı Alzheimer demansına ilerler (pMCI). Deney 6'dan itibaren DXSUM takip "
        "yörüngelerini tarayarak sMCI için geri dönüşsüz en az 22 ay kararlı takip, pMCI için "
        "doğrulanmış demans dönüşümü şartı aradık. Tanısı belirsiz veya geri dönen olguları "
        "(ör. 714 kohortunda 60 CN_converter, 19 no_dx, 16 MCI_revert_CN, 47 kısa takipli sMCI, "
        "2 AD_revert) dışarıda bıraktık."
    )
    r.para(
        "Nihai 2.692 olguluk ADNI kohortunda 3-sınıf (CN/MCI/AD) için 2.392 CV (984 / 1.110 / 298) "
        "+ 300 test (100/100/100), sMCI/pMCI için 601 CV (296/305) + 100 test (50/50) ve "
        "sCN/cAD ikili görevi için 1.314 olgu (932 sCN / 382 cAD) elde ettik."
    )

    r.h2("3.3 ADNIMERGE2 ve AT(N) biyobelirteç entegrasyonu")
    r.para(
        "Çok-modlu füzyonda gelecekten bilgi sızdırmamak için tüm temel AT(N) ölçümlerini "
        "temel MR tarihinden en fazla +180 gün sonrası ile sınırladık. İlk 714'lük kümede "
        "ADNIMERGE2 eşleşme oranı %97,2 (694/714) iken, genişletilmiş kohortta (N = 2.519 dökümü) "
        "klinik eşleşme %90,7 ve en az bir AT(N) ölçümü olan hasta oranı %76,1 oldu: "
        "BOS (ABETA42, TAU, PTAU) %45,4 · Amiloid PET (Centiloids) %54,6 · Tau PET (Braak) %31,9 · "
        "Plazma (p-Tau217, Aβ42/40, NfL, GFAP) %37,7."
    )

    # 4. KOD YAPISI VE ALGORITMALAR
    r.h1("4. KOD YAPISI VE ALGORİTMALAR", rule_before=True)
    r.h2("4.1 ADNI deney hattı ve modüller")
    r.para(
        "Ana deney çıktıları ve ara kayıtlar adni_egitim/cikti/ altında tutuluyor; "
        "ortak bölme, sağlık testleri, altı literatür mimarisi ve ONNX çıkarım zinciri ise "
        "uygulama/ ve onisleme/ klasörlerinde yer alıyor."
    )
    r.table(
        ["Klasör / Bileşen", "İçerik ve görevi"],
        [
            ["adni_egitim/cikti/deney1..5_*", "100 → 714 ADNI 1.5T ölçekleme, v1→v4 MNI geçişi ve hata analizi"],
            ["adni_egitim/cikti/deney6..9_*", "sMCI/pMCI etiketleri, ADNIMERGE2 füzyonu, Bayesyen GMM-MRF"],
            ["adni_egitim/cikti/deney10_3t_dis_test/", "1.501 bağımsız 3.0T sıfır-atış dış test ve üretici kırılımı"],
            ["adni_egitim/cikti/deney11_tam_veri_15t_3t/", "2.215 birleşik 1.5T+3.0T eğitimi ve M3T Transformer ablasyonu"],
            ["adni_egitim/cikti/deney12_xai_nicel_dogrulama/", "300 test taramasında nicel 3B Input×Gradient ve Grad-CAM"],
            ["adni_egitim/cikti/deney13_ileri_yontemler/", "ComBatCV, GPU difeomorfik SVF, FreeSurfer ref., Cube3D, K4"],
            ["adni_egitim/cikti/deney14_tam_kohort_ve_teknofest/", "Tam kohort (N = 2.692), asimetri kanalı, ConvNeXt-Tiny MIL, CatBoost"],
            ["uygulama/ + onisleme/", "6 literatür mimarisi, K1–K5 protokol, CI testleri, ONNX ve KararDestek API"],
        ],
        widths_cm=[6.2, 9.3],
        font_pt=8.4,
        aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    r.h2("4.2 Ön işleme, Bayesyen GMM-MRF ve asimetri kanalı")
    r.para(
        "Her ham ADNI 3B T1 hacmi sıfır bozuk dosya kaybıyla aşağıdaki dokuz adımdan geçer. "
        "Kayıt sonrası 3.0T taramalarda sabit 1.5T CN şablonu ile ortalama korelasyon "
        "(post-NCC) 0,697 oldu."
    )
    r.code_box([
        "Girdi : Ham 3B DICOM/NIfTI hacmi V_i, sabit 1.5T CN sablonu T_CN, TPM_CN",
        "1. V_i <- kanonik_RAS_yeniden_yonlendir(V_i)",
        "2. V_i <- kafatasi_ayikla(V_i)                     # otomatik beyin maskeleme",
        "3. V_i <- N4_bias_duzeltme(V_i)                    # B1 yogunluk duzeltmesi",
        "4. V_i <- nyul_udupa_yogunluk_uyumlastir(V_i)      # ureticiler arasi uyum",
        "5. V_i <- izotropik_ornekle(V_i, 1.8 mm3) -> kirp(96 x 112 x 96)",
        "6. V_i <- GPU_12DOF_afin_kayit(V_i, T_CN)          # GEOMETRY baslatici",
        "7. V_i <- maske_ici_zscore_kirp(V_i, [-5, +5])",
        "8. (GM_i, CSF_i) <- GPU_Bayesyen_GMM_MRF(V_i, TPM_CN)",
        "9. A_GM,i(z, y, x) <- GM_i(z, y, x) - GM_i(z, y, W - 1 - x)",
        "Cikti : X_3D = [GM_i, CSF_i, T1_i, A_GM,i]",
    ], title="Algoritma 1. Standartlaştırılmış ADNI ön işleme ve hemisferik asimetri üretimi")
    r.para(
        "Deney 8 kalite kontrolünde (714 dosya, 95,1 sn) üretilen GM ve BOS haritalarının "
        "beklenen biyolojik sırayı koruduğunu doğruladık: gri madde ortalaması CN (0,39894) > "
        "MCI (0,39819) > AD (0,39754) ve sMCI (0,39902) > pMCI (0,39736); BOS ortalaması "
        "AD (0,25211) > CN (0,25168) ve pMCI (0,25302) > sMCI (0,25167)."
    )

    r.h2("4.3 Çift-akışlı model ve kat-içi FCQ-mRMR algoritması")
    r.para(
        "Erken dönem AD atrofisi hipokampus ve entorinal kortekste hem ince hem asimetrik "
        "başladığı için 2.5B hipokampal kesit detayını 3B hacimsel asimetri ile birleştirdik. "
        "İki akış da sıralı-duyarlı kayıp (çapraz entropi + birikimli eşik BCE) ile eğitilir; "
        "her eğitim katının içinde FCQ-mRMR birleşik 256-boyutlu gömmeden en iyi 40 özniteliği seçer."
    )
    r.code_box([
        "Her egitim kati k in {0, 1, 2, 3, 4} icin:",
        "  Akis 1 (ConvNeXtTiny_25D_MIL):",
        "    [GM, CSF, T1] hacminden 10 sabit 160x160 kesit cikar:",
        "      4 koronal (y in {46,51,56,61}), 3 aksiyel (z in {34,42,50}), 3 sagittal (x in {32,48,64})",
        "    e_2.5D (128-d), p_2.5D <- ConvNeXtTiny_GatedMIL(kesitler)",
        "  Akis 2 (MedicalNet3D_Sym4Ch):",
        "    X_3D = [GM, CSF, T1, A_GM] hacmini 64x72x64 boyutuna getir",
        "    Rastgele sol-sag cevirmede A_GM isaretini ters cevir (A_GM <- -A_GM)",
        "    e_3D (128-d), p_3D <- MedicalNet_ResNet18_4Ch(X_3D)",
        "  Kayip: L_ord = L_CE(y_hat, y) + lambda_ord * sum BCE(sigmoid(logit_m), I[y >= m])",
        "  Kat-ici secim: S_k <- FCQ_mRMR([e_2.5D, e_3D]_tr, y_tr, K=40)",
        "  Meta-ogrenici: 0,45 CatBoost + 0,35 LightGBM + 0,20 L2-LogReg",
        "    Katman 0: Yalniz-MR | Katman B: MR + AT(N) | K2+AT(N): MMSE/CDRSB haric | K4: Tam",
    ], title="Algoritma 2. Çift-akışlı MR ve katmanlı AT(N) füzyon eğitimi")

    r.h2("4.4 Sistem ve akış diyagramları")
    r.para(
        "Aşağıdaki dört şekil, ikinci raporda tasarlanan ve kodda gerçekleştirilen sistem "
        "mimarisini ile ön işleme, eğitim ve klinik çıkarım akışlarını göstermektedir."
    )
    r.figure("Şekil 1. Altı katmanlı sistem mimarisi", "sekiller/mimari.png", max_width_cm=15.0, max_height_cm=16.5)
    r.figure("Şekil 2. Ön işleme akış diyagramı (A1)", "sekiller/akis_onisleme.png", max_width_cm=14.0, max_height_cm=18.5)
    r.figure("Şekil 3. Eğitim ve değerlendirme akış diyagramı (A2)", "sekiller/akis_egitim.png", max_width_cm=14.0, max_height_cm=18.5)
    r.figure("Şekil 4. Klinik çıkarım akış diyagramı (A3)", "sekiller/akis_tahmin.png", max_width_cm=14.0, max_height_cm=18.5)

    # 5. ADNI ON DENEY SONUCLARI
    r.h1("5. ADNI ÖN DENEY SONUÇLARI VE HATA ANALİZİ", rule_before=True)
    r.h2("5.1 İlk ölçekleme deneyleri (Deney 1–5)")
    r.para(
        "ADNI 1.5T verisinde kohortu 100'den 714 deneğe büyütürken ön işleme ve mimari "
        "iyileştirmelerinin kilitli test başarımına etkisi aşağıdaki tabloda özetlenmiştir."
    )
    r.table(
        ["Deney", "Denek (CV/Test)", "Görev ve ön işleme", "En iyi model", "Val F1", "Test F1", "Test AUC"],
        [
            ["Deney 1 (v1)", "100 (80/20)", "3-sınıf, soymasız", "ozel_3d_cnn_lgbm", "0,4216", "0,3618", "0,5321"],
            ["Deney 2 (v2)", "160 (128/32)", "CN vs AD, soyma", "resnet50/effnet_b0", "0,8033", "0,6825", "**0,8281**"],
            ["Deney 3 (v2)", "240 (192/48)", "3-sınıf, MIL", "resnet50", "0,5675", "0,5954", "0,7402"],
            ["Deney 4 (v3)", "492 (393/99)", "3-sınıf, 3-düzlem", "efficientnet_b0", "0,4838", "0,4789", "0,6619"],
            ["**Deney 5 (v4)**", "714 (624/90)", "3-sınıf, GPU MNI", "effnet_b0 (kalibre)", "0,4947", "**0,5123**", "**0,7061**"],
        ],
        widths_cm=[2.2, 2.2, 2.9, 3.0, 1.5, 1.7, 2.0],
        font_pt=8.2,
    )

    r.h2("5.2 Hata analizi: MCI sınır örtüşmesi ve yaş etkisi")
    r.para(
        "Deney 4 kilitli test kümesinde (N = 99) yaptığımız hata analizi (HATA_ANALIZI_RAPORU.md), "
        "projenin sonraki yönünü belirleyen üç net bulgu verdi:"
    )
    r.bullet(
        "Hataların çoğu MCI sınırında.",
        "Toplam 56 hatanın 48'i (%85,7) komşu sınıflar (CN↔MCI veya MCI↔AD) arasındaydı; "
        "doğrudan CN↔AD karışması yalnızca 8 (%14,3) olguda görüldü."
    )
    r.bullet(
        "Normal yaşlanma sağlıklı grubu karıştırıyor.",
        "Çapraz doğrulama çıktılarında 73 yaş altında sağlıklı bireylerin yanlışlıkla MCI/AD "
        "etiketi alma oranı %19,4 iken, 79 yaş üstünde %52,8'e yükseldi. Bu nedenle Deney 8'de "
        "yalnız sağlıklı kontroller üzerinde öğrenilen Ridge kovaryat artıklaştırmasını ekledik."
    )
    r.bullet(
        "Tarayıcı üreticisi farkı.",
        "GE cihazlarında doğruluk %49,5 iken Siemens'te %55,6 çıktı; bu fark Nyúl-Udupa "
        "yoğunluk uyumlaştırması ve üretici kovaryatlarının eklenmesine yol açtı."
    )
    r.para(
        "Ayrıca sürekli bütünleştirme hattımız (GitHub Actions) her push'ta Windows ve Ubuntu "
        "üzerinde sağlık testlerini (ayrılabilir sentetik BAcc = 1,000; rastgele etiket BAcc = 0,500) "
        "ve ONNX sayısal uyumunu (en büyük fark 1,9×10⁻⁶) doğrulamaya devam etmektedir."
    )

    # 6. PROBLEMLER VE COZUMLER
    r.h1("6. KARŞILAŞILAN PROBLEMLER VE ÇÖZÜMLER", rule_before=True)
    r.table(
        ["Sorun", "Neden", "Uygulanan çözüm"],
        [
            ["Hataların %85,7'sinin MCI sınırında toplanması", "Kesitsel T1'de ara evre örtüşmesi", "sMCI/pMCI görevi, GMM-MRF GM/CSF ve L–R asimetri kanalı eklendi"],
            ["İleri yaşta sağlıklıların AD sanılması (%52,8)", "Normal yaşlanma atrofisi", "CN grubunda öğrenilen yaş/cinsiyet/TIV/üretici Ridge artığı"],
            ["Tanısal döngüsellik riski", "MMSE/CDRSB'nin tanıya çok yakın olması", "Bilişsel testsiz Katman B ve MMSE/CDRSB hariç K2+AT(N) ayrıldı"],
            ["Çoklu-çerçeve 3.0T DICOM okuma", "Tek-kare okuyucu uyumsuzluğu", "≥80 kareli Enhanced Multi-Frame serileri destekleyen okuyucu"],
            ["SimpleITK MNI kaydının çökmesi", "MOMENTS başlatıcı + erken z-score", "GEOMETRY başlatıcıya geçildi, normalizasyon kayıt sonrasına alındı"],
            ["Türkçe klasör adı ve Windows cp1254 hatası", "UTF-8 dışı yol / konsol kodlaması", "8.3 kısa klasör yolu ve errors='replace' ayarı eklendi"],
            ["CUDA'nın sessizce devre dışı kalması", "monai≥1.4 ile cu124 uyumsuzluğu", "PyTorch cu126 (2.14.1) kanalına geçildi"],
            ["VRAM taşmasında 13× yavaşlama", "WDDM sistem RAM taşması", "%75 VRAM eşiği ve batch×accum sabitlemesi"],
            ["Koşu kayıtlarının birbirini ezmesi", "Koşu adında LR/boyut olmaması", "Koşu adına _lr_b_etiket eklendi, her epoch _son.pth kaydedildi"],
            ["DUA klinik veri paylaşım riski", "Bölme CSV'lerinde tanı sütunu", "Klinik sütunsuz bölme haritası + .gitignore koruması"],
        ],
        widths_cm=[4.9, 4.4, 6.2],
        font_pt=8.2,
        aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    # 7. MUHENDISLIK STANDARTLARI
    r.h1("7. MÜHENDİSLİK STANDARTLARI VE PROTOKOL UYUMU", rule_before=True)
    r.bullet("PROTOKOL K1–K5.", "Denek düzeyinde bölme, kilitli test, ortak ön işleme, sızıntısız dış test ve sentetik sağlık testi yalnız belgede değil kodda zorlanır.")
    r.bullet("Gizlilik ve DUA.", "Ham ADNI görüntüleri ve klinik sütun içeren CSV dosyaları Git deposuna asla konmaz; çıkarım sonrası ham veri kalıcı saklanmaz.")
    r.bullet("Açık kaynak lisansları.", "Yalnızca MIT, Apache-2.0 ve BSD-3 lisanslı bileşenler kullanıldı; GPL-3.0 kod projeye alınmadı.")
    r.bullet("Tekrarlanabilirlik.", "Her koşuda sabit tohum, git commit hash'i ve sürüm dökümü kaydedilir.")

    # 8. TAKVIM
    r.h1("8. GÜNCEL ZAMAN ÇİZELGESİ", rule_before=True)
    r.table(
        ["İş paketi", "H5–H7", "H8–H10", "H11–H12", "H13–H14", "Durum"],
        [
            ["15 makale incelemesi ve Ara Rapor 2", "■", "■", "", "", "Tamamlandı"],
            ["Ortak altyapı, 6 mimari, CI ve ONNX", "", "■", "", "", "Tamamlandı"],
            ["ADNI Deney 1–9 (1.5T, N = 100 → 714)", "", "■", "■", "", "Tamamlandı"],
            ["ADNI Deney 10–14 (N = 2.692, AT(N), XAI)", "", "", "■", "", "Tamamlandı"],
            ["**3. Ara Rapor (bu rapor)**", "", "", "", "■", "Tamamlandı"],
            ["4. Ara Rapor (Sonuçlandırma)", "", "", "", "■", "Sonraki rapor"],
        ],
        widths_cm=[6.4, 1.5, 1.6, 1.7, 1.7, 2.6],
        font_pt=8.5,
    )

    # KAYNAKLAR
    r.h1("KAYNAKLAR", rule_before=True)
    r.ref(1, "S. Korolev, A. Safiullin, M. Belyaev, Y. Dodonova", "Residual and plain convolutional neural networks for 3D brain MRI classification", "IEEE ISBI", "2017.")
    r.ref(2, "S. Chen, K. Ma, Y. Zheng", "Med3D: Transfer learning for 3D medical image analysis", "arXiv:1904.00625", "2019.")
    r.ref(3, "J. Wen vd.", "Convolutional neural networks for classification of Alzheimer's disease: Overview and reproducible evaluation", "Medical Image Analysis", "c. 63, 2020.")
    r.ref(4, "M. Böhle, F. Eitel, M. Weygandt, K. Ritter", "Layer-wise relevance propagation for explaining deep neural network decisions in MRI-based Alzheimer's disease classification", "Frontiers in Aging Neuroscience", "c. 11, 2019.")
    r.ref(5, "X. Zhang vd.", "An explainable 3D residual self-attention deep neural network for joint atrophy localization and Alzheimer's disease diagnosis using structural MRI", "IEEE J. Biomed. Health Inform.", "2021.")
    r.ref(6, "S. Qiu vd.", "Development and validation of an interpretable deep learning framework for Alzheimer's disease classification", "Brain", "c. 143, sy. 6, 2020.")
    r.ref(7, "B. Solano-Rojas, R. Villalón-Fonseca", "A low-cost three-dimensional DenseNet neural network for Alzheimer's disease early discovery", "Sensors", "c. 21, 2021.")
    r.ref(8, "E. Yagis vd.", "Effect of data leakage in brain MRI classification using 2D convolutional neural networks", "Scientific Reports", "c. 11, 2021.")
    r.ref(9, "Alzheimer's Disease Neuroimaging Initiative", "ADNI Data Use Agreement", "https://adni.loni.usc.edu")
    r.ref(10, "M. J. Cardoso vd.", "MONAI: An open-source framework for deep learning in healthcare", "arXiv:2211.02701", "2022.")
    r.ref(11, "F. Isensee vd.", "Automated brain extraction of multisequence MRI using artificial neural networks", "Human Brain Mapping", "c. 40, sy. 17, 2019.")
    r.ref(12, "N. J. Tustison vd.", "N4ITK: Improved N3 bias correction", "IEEE Trans. Med. Imaging", "c. 29, sy. 6, 2010.")

    r.save(KOK / "ARA-RAPOR-3-UYGULAMA.docx")


# =====================================================================
# 4. ARA RAPOR — SONUÇLANDIRMA VE DEĞERLENDİRME
# =====================================================================
def uret_rapor_4():
    r = RaporKurucu(
        doc_title="4. ARA RAPOR",
        subtitle="Sonuçlandırma ve Değerlendirme",
        author_lines=AUTHORS,
        advisor=ADVISOR,
        repo=REPO,
        pdf_subject="BSM 401 — 4. Ara Rapor (Sonuçlandırma ve Değerlendirme)",
    )
    r.add_cover()
    r.add_toc_placeholder([
        (1, "1. ÖZET VE NİHAİ MİMARİ", "3"),
        (2, "1.1 Önerilen çift-akışlı ve katmanlı mimari", "3"),
        (1, "2. NİHAİ YAZILIM YAPISI", "4"),
        (1, "3. ADNI KOHORTU VE SIZINTISIZ PROTOKOL", "6"),
        (1, "4. KAPSAMLI ADNI DENEY SONUÇLARI", "7"),
        (2, "4.1 Tek-modlu MR ve mimari ablasyon", "7"),
        (2, "4.2 Katmanlı AT(N) çok-modlu füzyon", "8"),
        (2, "4.3 Sıfır-atış 1.5T → 3.0T dış test ve üretici kırılımı", "9"),
        (2, "4.4 Nicel açıklanabilirlik (XAI) doğrulaması", "11"),
        (2, "4.5 Olumsuz ablasyonlar ve çıkarılan dersler", "12"),
        (2, "4.6 Literatür ile karşılaştırma", "13"),
        (1, "5. SONUÇ, HEDEFE ULAŞMA VE ÖNERİLER", "13"),
        (2, "5.1 Gereksinim ve hedef değerlendirmesi", "13"),
        (2, "5.2 Güçlü yönler", "14"),
        (2, "5.3 Kısıtlar ve gelecek çalışmalar", "14"),
        (1, "KAYNAKLAR", "15"),
        (1, "EKLER", "16"),
    ])

    # 1. OZET
    r.h1("1. ÖZET VE NİHAİ MİMARİ", rule_before=False)
    r.para(
        "Bu rapor, BSM 401 tasarım projesi kapsamında ADNI veri tabanı üzerinde yürüttüğümüz "
        "tüm çalışmaların nihai mimarisini, kapsamlı test sonuçlarını, açıklanabilirlik "
        "doğrulamasını ve hedefe ulaşma derecesini sunmaktadır. Proje sonunda yalnızca "
        "sınıflandırma başarımı yüksek değil; aynı zamanda veri sızıntısından arındırılmış, "
        "çok-merkezli olarak sınanmış ve hipokampal odağı istatistiksel olarak kanıtlanmış "
        "bir karar destek sistemi ortaya koyduk."
    )
    r.para(
        "ADNI temel T1-ağırlıklı MR kohortunu toplam 2.692 taramaya (748 adet 1.5T ve 1.944 adet "
        "3.0T; sıfır bozuk dosya) ölçekledik. Bunun yanında 1.501 bağımsız 3.0T olguda sıfır-atış "
        "alan-dışı genellemeyi, GE/PHILIPS/SIEMENS üreticileri arasındaki kararlılığı, katmanlı "
        "AT(N) biyobelirteç füzyonunu ve 300 kilitli test taramasında nicel 3B XAI doğrulamasını tamamladık."
    )

    r.h2("1.1 Önerilen çift-akışlı ve katmanlı mimari")
    r.numbered("1", "Ön işleme ve asimetri kanalı.",
               "Kanonik RAS yönlendirme, kafatası sıyırma, N4 düzeltme, Nyúl-Udupa yoğunluk "
               "uyumlaştırması, 1,8 mm³ yeniden örnekleme (96×112×96), sabit 1.5T CN şablonuna "
               "12-DOF GPU afin hizalama, Bayesyen GMM-MRF doku segmentasyonu (GM, CSF) ve "
               "sol-sağ gri madde asimetri kanalı (A_GM = GM − flip_LR(GM)).")
    r.numbered("2", "Çift-akışlı MR kodlayıcı.",
               "Akış 1 (ConvNeXtTiny_25D_MIL), 10 sabit hipokampal ve üç-düzlemli 160×160 kesiti "
               "Kapılı Dikkat MIL ile işler. Akış 2 (MedicalNet3D_Sym4Ch), 4-kanallı "
               "[GM, CSF, T1, A_GM] hacmini ön eğitimli 3B ResNet-18 ile kodlar. İki akış da "
               "sıralı-duyarlı kayıp ile eğitilir.")
    r.numbered("3", "Kat-içi FCQ-mRMR ve katmanlı AT(N) füzyon.",
               "Her eğitim katı içinde 256-boyutlu birleşik gömmeden en iyi 40 öznitelik seçilir. "
               "Dengeli meta-öğrenici (0,45 CatBoost + 0,35 LightGBM + 0,20 L2-LogReg) bunları "
               "dört iç içe katmanda (Katman 0 Yalnız-MR, Katman B bilişsel testsiz MR+AT(N), "
               "K2+AT(N) döngüselliksiz ve K4 tam çok-modlu) birleştirir.")
    r.numbered("4", "Klinik karar destek ve açıklanabilirlik.",
               "ONNX çıkarım katmanı (KararDestek), olasılık çıktıları, 3B Input×Gradient / "
               "Grad-CAM haritaları ve zorunlu uyarı: \"Bu sistem bir karar destek aracıdır; "
               "tek başına tanı yerine geçmez.\"")
    r.figure("Şekil 1. Altı katmanlı nihai sistem mimarisi", "sekiller/mimari.png", max_width_cm=15.0, max_height_cm=16.0)

    # 2. YAZILIM YAPISI
    r.h1("2. NİHAİ YAZILIM YAPISI", rule_before=True)
    r.table(
        ["Klasör / Modül", "İçerik", "Durum"],
        [
            ["adni_egitim/cikti/", "Deney 1–14 tüm ADNI tabloları, grafikleri, hata analizi ve XAI raporları", "Tamamlandı"],
            ["onisleme/", "onisle.py ve test_onisle.py — HD-BET, N4, MNI152, z-score, meta JSON", "Tamamlandı (CI yeşil)"],
            ["uygulama/ortak/", "Ortak eğitim döngüsü, grup bazlı bölme, K5 sağlık testi, ONNX, dış test", "Tamamlandı (CI yeşil)"],
            ["uygulama/ modeller", "P01, P02, P06 (LRP), P07 (ResAttNet), P11 (FCN+DPM), P12 (DenseNet)", "Tamamlandı"],
            ["uygulama/api/", "tahmin.py (KararDestek ONNX) ve isi_haritasi.py (Grad-CAM + oklüzyon)", "Tamamlandı (CI yeşil)"],
            ["makaleler/", "15 makale incelemesi (P01–P15, §13 doğrulama dâhil)", "Tamamlandı"],
            ["makale/", "Türkçe/İngilizce akademik makale taslakları, LaTeX ve yayın figürleri", "Tamamlandı"],
            ["rapor/", "Ara Rapor 2, 3, 4 (.md ve .docx), diyagramlar ve üretim betikleri", "Tamamlandı"],
        ],
        widths_cm=[4.2, 8.3, 3.0],
        font_pt=8.4,
        aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
    )
    r.figure("Şekil 2. Kullanım senaryosu (use-case) diyagramı", "sekiller/usecase.png", max_width_cm=14.8, max_height_cm=15.0)
    r.figure("Şekil 3. Veritabanı varlık-ilişki (ER) şeması", "sekiller/er.png", max_width_cm=14.8, max_height_cm=14.5)

    # 3. ADNI KOHORT
    r.h1("3. ADNI KOHORTU VE SIZINTISIZ PROTOKOL", rule_before=True)
    r.para(
        "Tüm ADNI deneylerinde bölme denek düzeyinde yapıldı (PROTOKOL K1) ve test kümeleri "
        "baştan kilitlendi (K2). Tüm ölçekleyiciler, CN-referanslı kovaryat regresyonları "
        "(Yaş, Cinsiyet, TIV, GE, Philips, 3T), ComBatCV ve FCQ-mRMR seçicileri yalnızca "
        "her eğitim katının kendi içinde öğrenildi."
    )
    r.table(
        ["ADNI Kohort / Görev", "Toplam (N)", "1.5T / 3.0T", "5-Katlı CV", "Kilitli test", "Amaç"],
        [
            ["Deney 1–5 (evrim)", "100 → 714", "714 / 0", "80 → 624", "20 → 90", "v1→v4 ön işleme"],
            ["Deney 6–9 (çok-modlu)", "714", "714 / 0", "624 / 242", "90 / 40", "sMCI/pMCI, ADNIMERGE2"],
            ["**Deney 10 (dış test)**", "**1.501**", "0 / 1.501", "— (1.5T donuk)", "**1.501** (356 s/pMCI)", "Sıfır-atış genelleme"],
            ["Deney 11 & 13", "2.215", "714 / 1.501", "1.915 / 538", "300 / 100", "Mimari ve K4 ablasyon"],
            ["Deney 14 (ara kayıt)", "2.519", "714 / 1.805", "2.219 / 546", "300 / 100", "Makale taslağı anı"],
            ["**Deney 14 (nihai)**", "**2.692**", "**748 / 1.944**", "**2.392 / 601**", "**300 / 100**", "**Nihai değerlendirme**"],
        ],
        widths_cm=[3.4, 2.0, 2.2, 2.5, 2.7, 2.7],
        font_pt=8.2,
    )
    r.para(
        "Kohortu 2.215'ten 2.692'ye büyütürken (+477 yeni denek, bozuk_dislanan = 0) kilitli "
        "dengeli test kümelerini (3-sınıf: 100/100/100; sMCI/pMCI: 50/50) birebir koruduk. "
        "sCN/cAD ikili görevi nihai kohortta 1.314 denek (932 sCN / 382 cAD) üzerinde "
        "5-katlı OOF olarak ölçüldü."
    )

    # 4. SONUCLAR
    r.h1("4. KAPSAMLI ADNI DENEY SONUÇLARI", rule_before=True)
    r.h2("4.1 Tek-modlu MR ve mimari ablasyon")
    r.para("A) Birleşik ADNI kohortunda (N = 2.215, Deney 11 ve 13) geniş model ve yöntem kıyaslaması:")
    r.table(
        ["Model / Yöntem", "sCN/cAD OOF AUC", "sMCI/pMCI Test F1 / AUC", "CN/MCI/AD Test F1 / BAcc / AUC"],
        [
            ["GMResAtt3D (sıfırdan 3B CNN)", "0,8917", "0,6297 / 0,6528", "0,4601 / 0,4667 / 0,6760"],
            ["Cube3D_GatedMIL (sıfırdan küp)", "0,8185", "0,3333 / 0,5808", "0,1667 / 0,3333 / 0,5891"],
            ["Cube3D_PatchTransformer", "0,6481", "0,3333 / 0,5916", "0,4867 / 0,4833 / 0,6489"],
            ["Diffeo_ModGM_Jac (GPU SVF)", "0,8487", "0,5556 / 0,6216", "0,4600 / 0,4633 / 0,6782"],
            ["VBM_GM_Artik_SVM (afin)", "0,9175", "0,5920 / 0,6824", "0,4935 / 0,4933 / 0,7029"],
            ["VBM + ComBatCV", "0,9026", "0,5920 / 0,6636", "0,5004 / 0,5033 / 0,7003"],
            ["MIL_3Kanal_ResNet50", "—", "0,6073 / 0,6836", "0,5190 / 0,5167 / 0,7001"],
            ["MIL_3Kanal_Transformer (M3T)", "—", "0,5773 / 0,6720", "0,4930 / 0,4867 / 0,6876"],
            ["MedicalNet3D_ResNet18 (3-ch)", "0,9088", "0,6190 / 0,6796", "0,5059 / 0,5167 / 0,6894"],
            ["FreeSurfer_ADSP_Ref (üst sınır)", "0,9583", "0,6808 / 0,7224", "0,5902 / 0,5867 / 0,7799"],
        ],
        widths_cm=[4.8, 2.7, 3.6, 4.4],
        font_pt=8.2,
    )
    r.figure("Şekil 4. Deney 13 yalnız-MR yöntem kıyaslaması (N = 2.215)",
             "../adni_egitim/cikti/deney13_ileri_yontemler/grafikler/deney13_yalniz_mr_kiyas.png",
             max_width_cm=15.0, max_height_cm=12.0)

    r.para("B) Nihai ADNI tam kohortunda (N = 2.692, Deney 14) önerilen çift-akış yalnız-MR modelleri:")
    r.table(
        ["Model", "sCN/cAD OOF F1 / AUC / BAcc", "sMCI/pMCI Test F1 / AUC / BAcc", "CN/MCI/AD Test F1 / AUC / BAcc"],
        [
            ["MedicalNet3D_Sym4Ch (+L-R)", "0,8247 / 0,9059 / 0,8415", "0,6162 / 0,6912 / 0,6200", "0,5335 / 0,7071 / 0,5400"],
            ["**ConvNeXtTiny_25D_MIL**", "**0,8755 / 0,9446 / 0,8843**", "**0,6270 / 0,7108 / 0,6300**", "**0,5860 / 0,7628 / 0,5967**"],
        ],
        widths_cm=[3.9, 3.9, 3.8, 3.9],
        font_pt=8.1,
    )
    r.para(
        "Önerilen ConvNeXtTiny_25D_MIL modeli yalnız MR ile sCN/cAD görevinde OOF AUC = 0,9446 "
        "ve BAcc = 0,8843 değerine ulaşarak birinci ve ikinci raporda belirlediğimiz hedefi "
        "(AD–sağlıklı BAcc ≥ %85, AUC ≥ 0,90) aştı. Üç sınıflı görevde ise saatler süren "
        "FreeSurfer yüzey rekonstrüksiyonu olmadan 0,5860 F1 / 0,5967 BAcc elde ederek "
        "398-öznitelikli üst sınır referansına (0,5902 F1 / 0,5867 BAcc) eşitlendi."
    )
    r.figure("Şekil 5. Deney 14 tam kohort yalnız-MR kıyaslaması (N = 2.692)",
             "../adni_egitim/cikti/deney14_tam_kohort_ve_teknofest/grafikler/deney14_yalniz_mr_kiyas.png",
             max_width_cm=15.0, max_height_cm=12.0)

    r.h2("4.2 Katmanlı AT(N) çok-modlu füzyon")
    r.para(
        "Uzunlamasına sızıntıyı engellemek için AT(N) ölçümleri temel MR'dan en fazla +180 gün "
        "sonrasıyla sınırlandırıldı. Aşağıdaki tablo tam kohort (N = 2.692) sonuçlarını gösterir:"
    )
    r.table(
        ["Füzyon katmanı (mRMR K=40 + hibrit)", "sMCI/pMCI OOF AUC", "sMCI/pMCI Test F1 / AUC / BAcc", "CN/MCI/AD Test F1 / AUC / BAcc"],
        [
            ["Yalnız-MR Olasılık (CatBoost)", "0,6594", "0,5968 / 0,7500 / 0,6200", "0,5771 / 0,7532 / 0,5833"],
            ["Yalnız-MR Derin Gömme (mRMR)", "0,4158", "0,5524 / 0,7232 / 0,5900", "0,4961 / 0,7574 / 0,5567"],
            ["**Katman B: MR + AT(N) (bilişsel yok)**", "0,7018", "**0,6862 / 0,7264 / 0,6900**", "**0,5840 / 0,7908 / 0,6167**"],
            ["Katman K2: MR + Klinik (MMSE/CDR yok)", "0,8246", "0,7565 / 0,8480 / 0,7600", "0,8485 / 0,9534 / 0,8500"],
            ["**Katman K2 + AT(N) (döngüselliksiz)**", "0,8396", "**0,7800 / 0,8224 / 0,7800**", "0,8396 / 0,9528 / 0,8400"],
            ["Katman K3: MR + Tam Klinik", "0,8253", "0,7596 / 0,8444 / 0,7600", "0,8831 / 0,9754 / 0,8833"],
            ["**Katman K4: Tam Çok-Modlu**", "**0,8434**", "**0,7599 / 0,8292 / 0,7600**", "**0,8764 / 0,9740 / 0,8767**"],
        ],
        widths_cm=[5.2, 2.3, 4.0, 4.0],
        font_pt=8.1,
    )
    r.para(
        "Hiçbir bilişsel test olmadan AT(N) biyobelirteçlerinin eklenmesi (Katman B), sMCI/pMCI "
        "Test F1 skorunu 0,5524'ten 0,6862'ye (+13,38 puan) ve 3-sınıf Test AUC'yi 0,7574'ten "
        "0,7908'e çıkardı. MMSE ve CDRSB dışlandığında bile (K2+AT(N)) sMCI/pMCI Test F1 0,7800 "
        "ve 3-sınıf Test AUC 0,9528 oldu. (Ara N = 2.519 kaydında Katman B sMCI/pMCI Test F1 = "
        "0,7396 ve K4 3-sınıf Test F1 = 0,8702; Deney 13'te K4 sMCI/pMCI OOF AUC = 0,8593 idi.)"
    )
    r.figure("Şekil 6. Deney 14 hibrit CatBoost ve K4 AT(N) çok-modlu sonuçları",
             "../adni_egitim/cikti/deney14_tam_kohort_ve_teknofest/grafikler/deney14_hibrit_catboost_k4.png",
             max_width_cm=15.0, max_height_cm=12.0)

    r.h2("4.3 Sıfır-atış 1.5T → 3.0T dış test ve üretici kırılımı")
    r.para(
        "Deney 10'da yalnızca 714 adet 1.5T taramayla eğitilen modelleri dondurup hiç görmedikleri "
        "1.501 adet bağımsız 3.0T taramada (356 sMCI/pMCI) sınadık. Üç sınıfta VBM_GM_Artik_SVM "
        "iç testteki 0,7209 AUC'den dış testte 0,6820'ye (−0,039) indi; sMCI/pMCI topluluğu "
        "0,6512 AUC (F1 = 0,6111) korudu. Tek-alan eğitimde az temsil edilen Philips cihazlarında "
        "düşüş gözlendi (Siemens AUC 0,6880 vs. Philips 0,6439)."
    )
    r.figure("Şekil 7. Deney 10 — 1.5T iç test vs 3.0T sıfır-atış dış test genellemesi (N = 1.501)",
             "../adni_egitim/cikti/deney10_3t_dis_test/grafikler/deney10_15t_vs_3t_genelleme.png",
             max_width_cm=15.0, max_height_cm=11.5)

    r.para("Ortak 1.5T + 3.0T eğitimi (Deney 14, N = 2.692) bu üretici açığını kapattı:")
    r.table(
        ["Alt grup (Kilitli test)", "3-sınıf (n)", "MR+AT(N) AUC", "K4 F1 / AUC", "sMCI/pMCI (n)", "MR+AT(N) AUC", "K4 F1 / AUC"],
        [
            ["Alan: 1.5T", "107", "0,7781", "0,9255 / 0,9925", "44", "0,7839", "0,7708 / 0,8437"],
            ["Alan: 3.0T", "193", "0,7936", "0,8464 / 0,9631", "56", "0,5891", "0,6621 / 0,7837"],
            ["Üretici: GE", "57", "0,7996", "0,9100 / 0,9884", "25", "0,8403", "0,8571 / 0,9722"],
            ["Üretici: PHILIPS", "39", "0,8149", "0,8808 / 0,9755", "17", "0,7286", "0,7167 / 0,9000"],
            ["Üretici: SIEMENS", "204", "0,7811", "0,8645 / 0,9694", "58", "0,6440", "0,7047 / 0,7622"],
        ],
        widths_cm=[2.9, 1.6, 2.2, 2.8, 1.7, 2.1, 2.2],
        font_pt=8.0,
    )
    r.para(
        "Üç sınıflı K4 altında tüm üreticilerde Test AUC > 0,969 oldu; MR+AT(N) altında ise "
        "Philips (0,8149) ≥ GE (0,7996) ≥ Siemens (0,7811) sıralaması elde edildi."
    )
    r.figure("Şekil 8. Deney 11 veri ölçekleme kıyaslaması",
             "../adni_egitim/cikti/deney11_tam_veri_15t_3t/grafikler/deney11_olcekleme_kiyas.png",
             max_width_cm=14.8, max_height_cm=11.0)

    r.h2("4.4 Nicel açıklanabilirlik (XAI) doğrulaması")
    r.para(
        "Deney 12'de bir iki örnek ısı haritası seçmek yerine 300 kilitli ADNI test taramasının "
        "tamamında istatistiksel doğrulama yaptık. Medial temporal lob (hipokampus + entorinal "
        "korteks) tüm beyin ortalamasına göre belirgin biçimde daha yüksek ilgi aldı:"
    )
    r.table(
        ["XAI yöntemi", "Ölçüt", "Değer", "p-değeri"],
        [
            ["3B Grad-CAM", "MTL zenginleşme oranı", "1,0760×", "8,12 × 10⁻⁷"],
            ["**3B Input×Gradient**", "MTL zenginleşme oranı", "**1,2459×**", "**6,74 × 10⁻¹⁷**"],
            ["**3B Input×Gradient**", "Hipokampal XAI vs. GM atrofisi (N=300)", "**r = 0,4195**", "**3,22 × 10⁻¹⁴**"],
            ["3B Input×Gradient", "Hipokampal XAI vs. CDRSB (N=266)", "r = 0,2407", "7,34 × 10⁻⁵"],
            ["3B Input×Gradient", "Hipokampal XAI vs. ADAS13 (N=264)", "r = 0,2004", "1,06 × 10⁻³"],
            ["3B Input×Gradient", "Hipokampal XAI vs. MMSCORE (N=266)", "r = −0,1898", "1,88 × 10⁻³"],
            ["2.5B MIL Grad-CAM", "Hipokampal XAI vs. GM atrofisi (N=300)", "r = 0,1664", "3,86 × 10⁻³"],
        ],
        widths_cm=[3.9, 6.2, 2.5, 2.9],
        font_pt=8.4,
    )
    r.figure("Şekil 9. Deney 12 — XAI ve nörobiyolojik korelasyon paneli (N = 300)",
             "../adni_egitim/cikti/deney12_xai_nicel_dogrulama/grafikler/xai_korelasyon_paneli.png",
             max_width_cm=15.0, max_height_cm=12.0)
    r.figure("Şekil 10. Deney 12 — CN, sMCI, pMCI ve AD örnek vaka XAI paneli",
             "../adni_egitim/cikti/deney12_xai_nicel_dogrulama/grafikler/xai_vaka_paneli_cn_smci_pmci_ad.png",
             max_width_cm=15.0, max_height_cm=12.0)

    r.h2("4.5 Olumsuz ablasyonlar ve çıkarılan dersler")
    r.bullet("Sıfırdan 3B küp ve Transformer ağları.", "Cube3D_GatedMIL ve Cube3D_PatchTransformer, N = 2.215 ölçeğinde bile ön eğitimli modellerin gerisinde kaldı (sMCI/pMCI Test AUC: 0,58–0,59 vs. 0,71).")
    r.bullet("Agresif GPU difeomorfik (SVF) kayıt.", "Yerel atrofiyi şablona aşırı büktüğü için sCN/cAD AUC'yi 0,9175'ten 0,8487'ye düşürdü; 12-DOF afin hizalama makro-yapısal atrofiyi daha iyi koruyor.")
    r.bullet("Denetimsiz ComBatCV.", "3-sınıf VBM F1'i çok sınırlı artırdı (0,4935 → 0,5004), ancak sCN/cAD kontrastını hafifçe zayıflattı (0,9175 → 0,9026).")
    r.bullet("MCI sınır örtüşmesi.", "Deney 4 hata analizinde toplam hataların %85,7'si komşu CN↔MCI / MCI↔AD sınırında toplandı; uç CN↔AD hatası yalnız %14,3 oldu.")

    r.h2("4.6 Literatür ile karşılaştırma")
    r.table(
        ["Çalışma", "Modalite / Mimari", "AD–CN AUC", "s/pMCI AUC", "3-Sınıf", "Dış test", "Nicel XAI"],
        [
            ["Korolev 2017 [1]", "3B VoxCNN / ResNet", "0,88", "~0,50–0,60", "—", "Hayır", "Hayır"],
            ["Wen 2020 [3]", "3B/2B CNN Denetim", "0,85–0,92", "0,68–0,74", "—", "AIBL/OASIS", "Hayır"],
            ["Lian 2020 [13]", "H-FCN Yama CNN", "0,95", "0,78", "—", "ADNI-1→2", "Yama"],
            ["Zhang 2021 [7]", "3D ResAttNet", "0,94", "0,76", "—", "Hayır", "Nitel"],
            ["Jang 2022 [14]", "M3T Transformer", "0,96", "—", "—", "AIBL/OASIS", "Dikkat"],
            ["**Bizim (MR)**", "ConvNeXt-Tiny + Med3D", "**0,945**", "**0,711**", "**F1 0,586**", "**1.5T→3T**", "**r = 0,42**"],
            ["**Bizim (MR+ATN)**", "mRMR + AT(N)", "—", "**0,726**", "**F1 0,584**", "3 üretici", "N = 300"],
            ["**Bizim (K4 Tam)**", "mRMR + CatBoost", "—", "**0,829 / 0,843**", "**F1 0,876**", "> 0,969", "N = 300"],
        ],
        widths_cm=[2.6, 3.0, 1.8, 2.0, 1.9, 2.2, 2.0],
        font_pt=7.9,
    )

    # 5. SONUC
    r.h1("5. SONUÇ, HEDEFE ULAŞMA VE ÖNERİLER", rule_before=True)
    r.h2("5.1 Gereksinim ve hedef değerlendirmesi")
    r.table(
        ["No", "Hedef / Gereksinim", "Durum", "Kanıt"],
        [
            ["FR-1 / FR-2", "DICOM/NIfTI kabul ve otomatik ön işleme", "Sağlandı", "ADNI N = 2.692 (0 bozuk), GPU 12-DOF + GMM-MRF"],
            ["FR-3 / FR-4", "Olasılık çıktıları ve XAI haritaları", "Sağlandı", "LRP, Grad-CAM, DPM, 3B Input×Gradient (r = 0,42)"],
            ["FR-5", "Çoklu mimarinin ortak protokolde kıyası", "Sağlandı", "ADNI Deney 1–14 ve 6 literatür modeli"],
            ["FR-6 / FR-7", "ONNX dışa aktarma ve çıkarım API'si", "Sağlandı", "onnx_disa_aktar.py (fark 1,9×10⁻⁶) + KararDestek"],
            ["FR-8–FR-10", "Web arayüzü, VT ve rol yönetimi", "Kısmi", "E1–E7 mock-up, ER ve API hazır; tam UI sonraki adım"],
            ["NFR-1", "AD–NC BAcc ≥ %85 ve AUC ≥ 0,90", "**Aşıldı**", "Yalnız-MR sCN/cAD: BAcc = 0,8843, AUC = 0,9446"],
            ["NFR-3–NFR-6", "Tekrarlanabilirlik, gizlilik, CI, lisans", "Sağlandı", "Sıfır kesişim, DUA uyumu, Win+Linux CI, MIT/BSD"],
        ],
        widths_cm=[2.3, 4.8, 2.1, 6.3],
        font_pt=8.3,
        aligns=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
    )

    r.h2("5.2 Güçlü yönler")
    r.bullet("Sızıntısız ADNI ölçeği.", "2.692 temel tarama, kilitli dengeli test kümeleri (300 ve 100) ve kat-içi FCQ-mRMR/kovaryat öğrenimi.")
    r.bullet("Alan-dışı ve üretici dayanıklılığı.", "1.501 bağımsız 3.0T olguda sıfır-atış test ve GE/Philips/Siemens kırılımında > 0,969 K4 AUC.")
    r.bullet("Dürüst klinik katmanlama.", "Bilişsel testsiz MR+AT(N) ve döngüselliksiz K2+AT(N) katmanları K4 tam füzyondan ayrı raporlandı.")
    r.bullet("Ölçülebilir açıklanabilirlik.", "300 kilitli test taramasında p = 3,22×10⁻¹⁴ düzeyinde hipokampal doğrulama.")

    r.h2("5.3 Kısıtlar ve gelecek çalışmalar")
    r.bullet("Kesitsel MR sınırı.", "Ham arşivde denek başına yalnız temel (t = 0) tarama bulunduğu için yıllık atrofi hızı (ΔGM/Δt) henüz modellenemedi.")
    r.bullet("ADNI-dışı dış doğrulama.", "Sonraki adımda OASIS-3 veya AIBL gibi bağımsız kohortlarda sıfır-atış test yapılması önerilmektedir.")
    r.bullet("Tam web arayüzü.", "Hazır KararDestek ONNX sınıfı ile E1–E7 ekranlarının FastAPI + React tabanlı klinik arayüze bağlanması.")
    r.bullet("Eksik AT(N) ölçümleri.", "Plazma p-Tau217 kapsama oranı arttıkça bilişsel testsiz Katman B duyarlılığı daha da yükselme potansiyeline sahiptir.")

    # KAYNAKLAR
    r.h1("KAYNAKLAR", rule_before=True)
    refs = [
        (1, "S. Korolev, A. Safiullin, M. Belyaev, Y. Dodonova", "Residual and plain convolutional neural networks for 3D brain MRI classification", "IEEE ISBI", "2017."),
        (2, "S. Chen, K. Ma, Y. Zheng", "Med3D: Transfer learning for 3D medical image analysis", "arXiv:1904.00625", "2019."),
        (3, "J. Wen vd.", "Convolutional neural networks for classification of Alzheimer's disease: Overview and reproducible evaluation", "Medical Image Analysis", "c. 63, 2020."),
        (4, "G. Folego vd.", "Alzheimer's disease detection through whole-brain 3D-CNN MRI", "Frontiers in Bioengineering and Biotechnology", "c. 8, 2020."),
        (5, "E. Yagis vd.", "Effect of data leakage in brain MRI classification using 2D convolutional neural networks", "Scientific Reports", "c. 11, 2021."),
        (6, "M. Böhle, F. Eitel, M. Weygandt, K. Ritter", "Layer-wise relevance propagation for explaining deep neural network decisions in MRI-based Alzheimer's disease classification", "Frontiers in Aging Neuroscience", "c. 11, 2019."),
        (7, "X. Zhang vd.", "An explainable 3D residual self-attention deep neural network for joint atrophy localization and Alzheimer's disease diagnosis using structural MRI", "IEEE J. Biomed. Health Inform.", "2021."),
        (8, "M. Dyrba vd.", "Improving 3D convolutional neural network comprehensibility via interactive visualization of relevance maps", "Alzheimer's Research & Therapy", "c. 13, 2021."),
        (9, "G. M. Hoang vd.", "A reproducible 3D convolutional neural network with dual attention module (3D-DAM) for Alzheimer's disease classification", "arXiv:2310.12574", "2023."),
        (10, "D. Jin vd.", "Generalizable, reproducible, and neuroscientifically interpretable imaging biomarkers for Alzheimer's disease", "Advanced Science", "c. 7, 2020."),
        (11, "S. Qiu vd.", "Development and validation of an interpretable deep learning framework for Alzheimer's disease classification", "Brain", "c. 143, sy. 6, 2020."),
        (12, "B. Solano-Rojas, R. Villalón-Fonseca", "A low-cost three-dimensional DenseNet neural network for Alzheimer's disease early discovery", "Sensors", "c. 21, 2021."),
        (13, "C. Lian vd.", "Hierarchical fully convolutional network for joint atrophy localization and Alzheimer's disease diagnosis using structural MRI", "IEEE TPAMI", "c. 42, 2020."),
        (14, "J. Jang, D. Hwang", "M3T: Three-dimensional medical image classifier using multi-plane and multi-slice transformer", "IEEE/CVF CVPR", "2022."),
        (15, "N. J. Dhinagar vd.", "Video and synthetic MRI pre-training of 3D vision architectures for neuroimage analysis", "arXiv:2309.04651", "2023."),
        (16, "Alzheimer's Disease Neuroimaging Initiative", "ADNI Data Use Agreement", "https://adni.loni.usc.edu", ""),
        (17, "D. S. Marcus vd.", "Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI data", "J. Cogn. Neurosci.", "c. 19, sy. 9, 2007."),
        (18, "M. J. Cardoso vd.", "MONAI: An open-source framework for deep learning in healthcare", "arXiv:2211.02701", "2022."),
        (19, "F. Isensee vd.", "Automated brain extraction of multisequence MRI using artificial neural networks", "Human Brain Mapping", "c. 40, sy. 17, 2019."),
        (20, "N. J. Tustison vd.", "N4ITK: Improved N3 bias correction", "IEEE Trans. Med. Imaging", "c. 29, sy. 6, 2010."),
    ]
    for item in refs:
        r.ref(*item)

    # EKLER
    r.h1("EKLER", rule_before=True)
    r.h2("Ek A — ADNI deney dizini")
    r.table(
        ["Deney", "Klasör", "Kapsam"],
        [
            ["Deney 1–5", "adni_egitim/cikti/deney1..5_*", "100 → 714 denek 1.5T ölçekleme ve v1→v4 MNI geçişi"],
            ["Deney 6–9", "adni_egitim/cikti/deney6..9_*", "sMCI/pMCI, ADNIMERGE2 ve Bayesyen GMM-MRF"],
            ["Deney 10", "adni_egitim/cikti/deney10_3t_dis_test/", "1.5T → 3.0T sıfır-atış dış test (N = 1.501)"],
            ["Deney 11", "adni_egitim/cikti/deney11_tam_veri_15t_3t/", "N = 2.215 birleşik eğitim ve M3T ablasyonu"],
            ["Deney 12", "adni_egitim/cikti/deney12_xai_nicel_dogrulama/", "N = 300 nicel 3B XAI doğrulaması"],
            ["Deney 13", "adni_egitim/cikti/deney13_ileri_yontemler/", "ComBatCV, difeomorfik SVF, FreeSurfer ref., K4 AT(N)"],
            ["Deney 14", "adni_egitim/cikti/deney14_tam_kohort_ve_teknofest/", "Tam kohort N = 2.692, asimetri kanalı, ConvNeXt-Tiny MIL"],
        ],
        widths_cm=[2.2, 6.2, 7.1],
        font_pt=8.1,
        aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    r.h2("Ek B — Ekip içi iş bölümü")
    r.table(
        ["Ekip üyesi", "Makaleler", "Modeller", "Ek sorumluluklar"],
        [
            ["Baran Yeşilyurt (G231210078)", "P01–P05", "P01, P02", "Ortak altyapı, PROTOKOL, ön işleme, CI, ONNX/API"],
            ["Ahmet Görkem Yavuz (G231210032)", "P06–P10", "P06, P07", "Gereksinim analizi, use-case, E1–E7, XAI doğrulama"],
            ["Ertuğrul Kabaoğlu (G231210376)", "P11–P15", "P11, P12", "Sistem mimarisi, ER, akış diyagramları, Gantt"],
        ],
        widths_cm=[4.5, 2.0, 2.0, 7.0],
        font_pt=8.2,
        aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
    )

    r.save(KOK / "ARA-RAPOR-4-SONUCLANDIRMA.docx")


if __name__ == "__main__":
    uret_rapor_3()
    uret_rapor_4()
