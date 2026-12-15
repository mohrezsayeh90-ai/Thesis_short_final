"""Literature figures and linear ordering of the results gallery."""

import base64
import io
import json
import re

import fitz
from PIL import Image


LITERATURE = (
    ("۲–۱", "هندسهٔ کانال و تمرکز ذرات",
     "توزیع ذرات در کانال مستقیم و موج‌دار با تغییر عدد رینولدز و نسبت اندازهٔ ذره به کانال تغییر می‌کند.",
     "Mao et al. · 2023", "10.1017/jfm.2023.558", "figs/literature-revision/channel-focusing-original.pdf"),
    ("۲–۲", "کنترل چند ذره با جریان موضعی",
     "گرمایش موضعی با لیزر، جریان لازم برای هدایت ذرات و تشکیل آرایش را ایجاد می‌کند.",
     "Erben et al. · 2024", "10.1038/s41377-024-01406-4", "figs/chapter2-literature/05_Erben_Fig02.pdf"),
    ("۲–۳", "حرکت ذره در میدان مغناطیسی چرخان",
     "مسیر ذره در آزمایش و شبیه‌سازی، همراه با موقعیت ذره و تحریک مغناطیسی.",
     "Klingbeil et al. · 2020", "10.1038/s41598-020-65380-8", "figs/literature-revision/magnetic-orbit-original.pdf"),
    ("۲–۷", "طراحی هندسه برای هدایت ذره",
     "نمونه‌ای از بهینه‌سازی هندسهٔ کانال برای نزدیک‌کردن مسیر ذره به مسیر هدف.",
     "Andreasen · 2020", "10.1007/s00158-019-02483-5", "figs/literature-revision/inverse-wall-original.pdf"),
)

AFTER_FIGURE = {
    "۴–۱": ("particle", 1, "forward", "پیش‌بینی زندهٔ مسیر تک‌ذره"),
    "۴–۶": ("particle", 1, "inverse", "بازپخش تشکیل آرایش ذرات"),
    "۴–۱۲": ("channel", 2, "forward", "رسم پروفایل و رهاسازی ذره"),
    "۴–۲۰": ("channel", 2, "inverse", "بازپخش بازسازی پروفایل ورودی"),
    "۴–۴۱": ("channel", 4, "forward", "رسم دیواره و رهاسازی ذره"),
    "۴–۴۶": ("channel", 4, "inverse", "بازپخش هدایت ذره تا خروجی هدف"),
}


def original_image(path):
    with fitz.open(path) as document:
        page = document[0]
        scale = 2000 / max(page.rect.width, page.rect.height)
        raster = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    image = Image.frombytes("RGB", (raster.width, raster.height), raster.samples)
    data = io.BytesIO()
    image.save(data, format="WEBP", lossless=True, method=5)
    return "data:image/webp;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def literature_slides(folder):
    yield dict(section="literature", kind="method", title="از میدان جریان تا مسیر ذره")
    for number, title, caption, credit, doi, source in LITERATURE:
        yield dict(section="literature", kind="figure", number=number, title=title,
                   caption=caption, credit=credit, source="https://doi.org/" + doi,
                   image=original_image(folder.parents[1] / source))


def results_slides(folder):
    source = (folder / "05-defense-results.html").read_text()
    bundle = json.loads(re.search(
        r'<script id="bundle" type="application/json">(.*?)</script>', source, re.S)[1])
    figures = bundle["figures"]
    assert len(figures) == 12
    assert AFTER_FIGURE.keys() <= {figure["number"] for figure in figures}
    for figure in figures:
        yield dict(figure, section="results", kind="figure")
        if figure["number"] in AFTER_FIGURE:
            kind, phase, mode, title = AFTER_FIGURE[figure["number"]]
            yield dict(section="results", kind=kind, phase=phase, mode=mode, title=title)
