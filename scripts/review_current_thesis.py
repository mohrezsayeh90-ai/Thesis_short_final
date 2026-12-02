"""Apply the current yellow/green scientific review without editing thesis prose."""
import json,re,unicodedata
from pathlib import Path
import fitz
ROOT=Path(__file__).resolve().parents[1]

def norm(s):
    s=s.translate(str.maketrans({'ͬ':'ی','ͺ':'ک','ͷ':'ک','ͽ':'گ','ۀ':'ه'}))
    s=unicodedata.normalize('NFKC',s).translate(str.maketrans('يك۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩','یک01234567890123456789'))
    s=s.translate(str.maketrans({'ۀ':'ه','ە':'ه'}))
    return ''.join(c for c in s if c.isalnum())

# Exact passages; green flags are review questions, not findings of invalidity.
PASSAGES=[
('green','بررسی فاصله، سازگاری هندسی برنامه‌ها را در مدلِ بدون برهم‌کنش هیدرودینامیکی میان ذرات ارزیابی می‌کند.','اعتبار فرض حذف برهم‌کنش در آرایش‌های پرتراکم باید توجیه شود.'),
('green','در معادلات جریانِ به‌کاررفته در این پژوهش، نیروی ناشی از حرکت ذره به‌عنوان جملهٔ منبع وارد نشده است','دامنهٔ اعتبار اثر یک‌طرفه در آرایش‌های چندذره‌ای.'),
('green','مدل پیش‌بینی مغناطیسی از تقریب بیش‌میرا استفاده می‌کند.','لزوم کنترل نسبت زمان آرامش به زمان تغییر تحریک؛ خود فرض به معنی شکست نیست.'),
('green','حرکت براونی، گرانش، گذرای اینرسی و تصحیح درگ','بازپخش با همان فرض‌های حذف‌شده اعتبار فیزیکی آن فرض‌ها را مستقل تأیید نمی‌کند.'),
('green','میدان حامل از تقریب مرتبهٔ اول مقاله محاسبه شد.','آزمون حرکت ذره با میدان تجویزی، اعتبارسنجی مستقل حل‌گر جریان FEM نیست.'),
('green','نیروی برآ از منحنی شکل','بخشی از مدل مرجع از منحنی منتشرشده وارد شده؛ استقلال آزمون باید تفکیک شود.'),
('green','شرط پذیرش برای معیار جدید سرعت عرضی تعریف نشد.','معیار عرضی جدید آستانهٔ قبولی مشخص ندارد.'),
('green','خطای اپراتور مستقیم می‌تواند با تغییر پروفایل نامزد در برازش جبران شود.','خطای جانشین می‌تواند مجهول بازسازی‌شده را منحرف کند.'),
('green','پوشش محدود مسیرها نیز تمایز میان پروفایل‌های سازگار را دشوار می‌کند.','ابهام و شناسایی‌پذیری بازسازی.'),
('green','بازتولید دو مسیر برای تأیید کل میدان کافی نیست.','بازپخش دقیق مسیر دلیل صحت میدان نیست.'),
('green','مسیرهای مشابه می‌توانند با پروفایل‌ها و میدان‌های متفاوت سازگار باشند.','عدم تضمین شناسایی یکتای میدان از مسیر محدود.'),
('green','مکان و سرعت اولیه و زمان پاسخ استوکس معلوم بودند.','نتایج بدون زمان به معلوم‌بودن اطلاعات اولیه و زمان پاسخ متکی‌اند.'),
('green','تنظیم مشترک شکل اصلی پس از برازش','انتخاب تنظیم نمایشی پس از مشاهدهٔ نتایج؛ خطر تعمیم عملکرد منتخب.'),
('green','در میان تنظیمات واجد شرط، کمترین میانهٔ هجده برازش ملاک نمایش بود.','انتخاب بهترین تنظیم، عملکرد کل تنظیمات نیست.'),
('green','این مقایسه پس از برازش، روی داده‌های مصنوعی انجام شد.','انتخاب پس از برازش و نبود آزمون تجربی مستقل در این مقایسه.'),
('green','این نتایج از مشاهدات مصنوعی','تعمیم به دادهٔ آزمایشگاهی از این آزمون به‌تنهایی نتیجه نمی‌شود.'),
('green','از تلرانس، مقیاس دامنه از ارتفاع‌های خروج شبکهٔ درشت تعیین شد.','طراحی نهایی با FEM اصلاح شده؛ نتیجه صرفاً پیش‌بینی مستقل شبکه نیست.'),
('green','اختلاف دو شبکه، حساسیت ارتفاع خروج به این دو گسسته‌سازی را نشان می‌دهد.','دو شبکه به‌تنهایی اثبات همگرایی مجانبی یا اعتبارسنجی کامل FEM نیست.'),
('yellow','باقیماندهٔ مومنتوم در نه نمونه از ده نمونهٔ نمایشی از آستانهٔ','عبور از معیار باقیماندهٔ مومنتوم.'),
('yellow','فقط دو آزمون سهموی','قبولی محدود معیار مومنتوم.'),
('yellow','در طرح گسترده،','قبولی ناقص در تنظیم دوازده‌ذره‌ای؛ ادامهٔ بند بررسی شود.'),
('yellow','خطا با تعداد ذرات در همهٔ خانواده‌ها یکنواخت نبود.','افزایش داده بهبود یکنواخت بازسازی نداشته است.'),
('yellow','به همین دلیل افزایش تعداد مسیرها کاهش یکنواخت خطای ورودی را تضمین نمی‌کند.','محدودیت روند خطا با تعداد ذره.'),
]
FIGURES=[
('72',0,'green','fig:training-inlet-final','بخشی از تاریخچهٔ نمایشی برآورد شده است؛ این پرچم صرفاً برای بازبینی منشأ منحنی است.'),
('82',0,'green','fig:training-wall-final','بخشی از تاریخچهٔ نمایشی برآورد شده است؛ این پرچم صرفاً برای بازبینی منشأ منحنی است.'),
('91',0,'yellow','fig:results-inverse-timed-replay','پروفایل همین نمونه خطای بازسازی ۴۰٫۵۱۴ درصد دارد.'),
('75',0,'yellow','fig:results-forward-flow-fields-1','خطای فشار نمونهٔ بتا در این مجموعه ۵٫۹۸۵ درصد است.'),
('91',1,'yellow','fig:results-inverse-timed-fields','خطای پروفایل و میدان همین نمونه بیش از پنج درصد گزارش شده است.'),
('93',0,'yellow','fig:inverse-count-errors','خانه‌های بیش از پنج درصد در نقشهٔ خطای بازسازی.'),
('107',0,'yellow','fig:untimed-count-coverage','خطاهای بالای آستانه در بعضی تعدادها و پوشش‌ها.'),
('77',0,'yellow','fig:inlet-field-error-hist','دنبالهٔ خطای فشار بالاتر از پنج درصد در خود هیستوگرام.'),
('104',0,'green','fig:results-inverse-geometry','تنظیم این شکل پس از برازش از بین تنظیمات واجد شرط انتخاب شده است.'),
]

def page_index(page):
    text=''; entries=[]
    for block in page.get_text('rawdict',flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks']:
        for line in block.get('lines',[]):
            for sp in line['spans']:
                for c in sp['chars']:
                    n=norm(c['c']);text+=n;entries.extend([fitz.Rect(c['bbox'])]*len(n))
    return text,entries

def mark(doc):
    records=[]; indexes=[page_index(p) for p in doc]
    def add(page,rects,color,reason,kind,anchor):
        rgb=(.35,1,.35) if color=='green' else (1,1,0)
        for r in rects:
            if r.is_empty:continue
            if kind=='figure':
                an=page.add_rect_annot(r);an.set_colors(stroke=rgb,fill=rgb);an.set_opacity(.16);an.set_border(width=2)
            else:
                an=page.add_highlight_annot(r);an.set_colors(stroke=rgb);an.set_opacity(.38)
            an.set_info(title='بازبینی نتایج و فرض‌ها',content=reason);an.update()
        records.append(dict(pdf_page=page.number+1,printed_page=page.get_label(),color=color,kind=kind,anchor=anchor,reason=reason))
    for color,anchor,reason in PASSAGES:
        q=norm(anchor);found=False
        for i,(text,positions) in enumerate(indexes):
            start=text.find(q)
            if start<0:continue
            found=True;groups={}
            for r in positions[start:start+len(q)]:
                key=round(r.y0,1);groups[key]=groups.get(key,fitz.Rect(r))|r
            add(doc[i],list(groups.values()),color,reason,'text',anchor)
        if not found: raise ValueError('Unmatched review passage: '+anchor)
    # Explicit percentages, including Persian decimals. Do not mark ranges or upper
    # bounds stated as acceptance criteria as actual failed measurements.
    digitmap=str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫','01234567890123456789.')
    for page in doc:
        for block in page.get_text('dict',flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks']:
            for line in block.get('lines',[]):
                text=''.join(s['text'] for s in line['spans']); plain=unicodedata.normalize('NFKC',text).translate(digitmap)
                if '٪' not in plain and '%' not in plain:continue
                if any(w in norm(text) for w in [norm('کمتر از'),norm('زیر آستانه'),norm('شرط پذیرش')]):continue
                for m in re.finditer(r'(\d+(?:\.\d+)?)\s*[%٪]',plain):
                    value=float(m[1])
                    if 5<value<100:
                        # Require a matching explicit source value to exclude axis
                        # scales, counts, and acceptance thresholds.
                        if value not in {5.985,15.931,9.776,9.199,40.514,25.084,30.321,30.191,16.069,30.786}:continue
                        add(page,[fitz.Rect(line['bbox'])],'yellow','خطای گزارش‌شده بالاتر از ۵ درصد.','text',m[0])
    # Locate full embedded PDF figures using their placement matrices, including
    # rotated landscape pages; keep annotations in unrotated page coordinates.
    aux=(ROOT/'build/chapters/results.aux').read_text()
    figure_labels=re.findall(r'\\newlabel\{(fig:[^}]+)\}\{\{[^}]+\}\{([^}]+)\}',aux)
    for label,ordinal,color,anchor,reason in FIGURES:
        label=next(pg for key,pg in figure_labels if key==anchor)
        ordinal=[key for key,pg in figure_labels if pg==label].index(anchor)
        page=next(p for p in doc if p.get_label()==label)
        forms={n:(xref,fitz.Rect(box)) for xref,n,parent,box in page.get_xobjects() if parent==0}
        tokens=re.findall(rb'/[^\s]+|[-+]?(?:\d*\.\d+|\d+)|[A-Za-z]+',page.read_contents())
        stack=[];ctm=fitz.Matrix(1,0,0,1,0,0);args=[];placed=[]
        for token in tokens:
            if token==b'q':stack.append(fitz.Matrix(ctm));args=[]
            elif token==b'Q':ctm=stack.pop();args=[]
            elif token==b'cm':
                if len(args)>=6:ctm=fitz.Matrix(*map(float,args[-6:]))*ctm
                args=[]
            elif token==b'Do':
                if args and args[-1].startswith(b'/'):
                    name=args[-1][1:].decode()
                    if name in forms:placed.append(forms[name][1]*ctm*page.transformation_matrix)
                args=[]
            elif token.startswith(b'/') or re.fullmatch(rb'[-+]?(?:\d*\.\d+|\d+)',token):args.append(token)
            else:args=[]
        rect=placed[ordinal];assert rect.width>100 and rect.height>80,(anchor,rect)
        add(page,[rect],color,reason,'figure',anchor)
    out=ROOT/'docs/scientific_review_current.json'
    out.write_text(json.dumps({'high_error_threshold_percent':5,'green_means':'موارد جدی برای بررسی، نه اثبات نادرستی مدل','marks':records},ensure_ascii=False,indent=2)+'\n')
    print('Scientific review:',len(records),'items;',len({r['pdf_page'] for r in records}),'pages')
