import json,csv,html,re,hashlib,subprocess,collections
import fitz
from pathlib import Path
from docx import Document
from docx.shared import Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
R=Path(__file__).resolve().parents[1];D=R/'docs/comments_audit_141'
with fitz.open(R/'thesis.pdf') as thesis_document:current_pages=len(thesis_document)
current_pages_fa=str(current_pages).translate(str.maketrans('0123456789','۰۱۲۳۴۵۶۷۸۹'))
a=json.loads((D/'action_plan.json').read_text());inv=json.loads((D/'mapped_inventory.json').read_text())
BASE='24cf6024';URL='https://github.com/mohrezsayeh90-ai/Thesis_short_final/blob/main'
def category(x):
 if x.get('completed'):return '✅ انجام‌شده'
 if x.get('deferred_reason'):return 'موکول‌شده'
 if x['status'] in ['قبلاً انجام شده','در نسخهٔ فعلی سازگار']:return 'موجود و تأییدشده'
 if x['status']=='در این گزارش انجام شد':return 'پاسخ‌داده‌شده در ممیزی'
 if x['status']=='بخشی انجام شده':return 'نیمه‌انجام‌شده'
 if x['status'] in ['موکول به اجازهٔ جداگانه','به اولویت بعد موکول شده']:return 'موکول‌شده'
 return 'باقی‌مانده یا نیازمند بررسی'
counts=collections.Counter(category(x) for x in a)
intro='''این گزارش، پیگیری اصلاحات پس از مرحلهٔ شناسایی است. مبنای شناسایی نسخهٔ ۱۴۱صفحه‌ای ثبت 24cf6024 بود؛ نسخهٔ فعلی پایان‌نامه ۱۴۲ صفحه دارد. موارد ۱ تا ۱۵ قبلاً تکمیل شدند. در بازهٔ ۱۵ تا ۲۵، اصلاحات فوریِ ۱۶، ۱۷، ۱۸، ۲۳ و ۲۴ اجرا شدند؛ ۱۵، ۱۹، ۲۱ و ۲۵ از قبل تأییدشده‌اند. در بازهٔ ۲۶ تا ۳۲، مورد ۲۶ قبلاً انجام شده و موارد ۲۷ تا ۳۲ تکمیل شدند. در بازهٔ ۳۳ تا ۴۲، هشت اصلاح متنی اجرا شد، مورد ۳۹ از قبل انجام شده بود و اعتبارسنجی عددی FEM در مورد ۳۸ برای مرحلهٔ آخر باقی ماند. چهار مورد ۴۳ تا ۴۶ نیز اکنون تکمیل شدند؛ فقط موارد ۲۰، ۲۲ و ۳۸ به‌عنوان کارهای موکول‌شده باقی‌اند. موارد ۲۰ و ۲۲، به‌دلیل نیاز به بازبینی گسترده و تطبیق لاگ، همچنان برای مرحلهٔ آخر با علامت ❌ باقی مانده‌اند.

فهرست ورد دارای ۲۴۹ ردیف است: ۵۲ یادداشت، ۱۴۳ هایلایت و ۵۴ متن قرمز. ۵۲ یادداشت با ادغام تکرارها به ۴۶ کار مستقل تبدیل شد. هایلایت و قرمزبودن متن به‌تنهایی دستور حذف، تغییر عدد یا محاسبهٔ تازه محسوب نشده است.

شمارهٔ چاپی با شمارهٔ PDF متفاوت است. محل مستقیم یادداشت‌ها با بخش، صفحه/بازهٔ صفحات فعلی و خط منبع مشخص شده است. در فهرست کامل، تطبیق بعضی نشانه‌های فصل دوم و متن‌های حذف‌شده مضمونی است و صریحاً برچسب خورده؛ این‌ها محل مرتبط‌اند و ادعای وجود عین جملهٔ قدیمی ندارند. شماره‌های داخل شرحِ هر یادداشت، متعلق به همان نسخهٔ قدیمی‌اند مگر ستون محل فعلی. محل اصلاحات فوری تا مورد ۴۶ مستقیم کنترل شده است؛ برای سایر موارد، محل مبنا به صفحهٔ متناظر جدید منتقل شده و قطعیت تطبیق در فهرست کامل مشخص است.

متن فصل دوم کوتاه‌شدهٔ جدید و روش فعلی بازسازی بدون زمان، مبنا می‌مانند. درصدهای قدیمی خطای نسبی v به معیار جدید برنمی‌گردند. تغییر توضیح روش یا حذف محدودیت علمی، نباید رفتار مدل واقعاً استفاده‌شده را متفاوت معرفی کند.
'''
notes='''۱. سمت دکتر محمد صادق کریمی با تأیید کاربر استاد مشاور است و در هر دو جلد درج شد.
۲. اعداد ۱۶۰۰۰ و ۳۲۰۰۰ در یادداشت با آموزش گزارش‌شدهٔ فعلی، ۱۶۰۰، ۳۰۰۰ و ۲۰۸، اختلاف دارند؛ تغییر باید بر پایهٔ لاگ باشد.
۳. در A31، شرح اصلی با نمایش پاسخ پایه و اصلاح آموخته‌شده کوتاه شد؛ فرمول‌های صریح در یادداشت فنیِ مخزن محفوظ‌اند. مدل و معادلات کامل تغییر نکرده‌اند.
۴. مختصات ۰٫۰۱۲۵۱ و ۰٫۲۸۷۴۹ را نمی‌توان به مثال‌های ۰٫۰۳ و ۰٫۰۱ تبدیل کرد؛ مقدار دقیق و شرط فاصله از دیواره باید حفظ شود.
۵. در بحث نویز، بذر یعنی مقدار آغازگر تولید نویز؛ چینش ذرات هم‌معنی آن نیست.
۶. اتصال محدود دو جمله در A27 با دستور اجرای بازهٔ ۲۶ تا ۳۲ انجام شد؛ اعتبارسنجی تازهٔ حل‌گر FEM همچنان به اولویت بعد موکول است. بی‌بعدسازی سراسری A20 و تطبیق گام‌های آموزش A22 نیز در این نوبت برای مرحلهٔ آخر ثبت شدند.
۷. حذف نام حالت منتخب از کپشن هیستوگرام نباید منشأ نمونه‌برداری منتخب را پنهان یا آن را آزمون همهٔ حالات معرفی کند؛ جزئیات می‌توانند در روش و منشأ داده بمانند.
۸. ترتیب کتاب‌نامه در نسخهٔ مبنا با ۶۰ مرجع و در نسخهٔ فعلی با ۶۳ مرجع مطابق نخستین استناد است؛ دو مدخل تازه مربوط به Adam و L-BFGS هستند و منبع موجود لاگاریس نیز اکنون در روش استناد شده است. تکرار مرجع ۱ پس از ۱۶ لزوماً خطا نیست.
'''
intro=intro.replace('۱۴۲',current_pages_fa)
md=['# پیگیری اصلاحات پایان‌نامه — تا مورد ۴۶','',intro,'## نتیجهٔ دسته‌بندی','', '\n'.join(f'- {k}: {v}' for k,v in counts.items()),'', '## نکات تعیین‌کننده پیش از اجرا','',notes,'## فهرست ۴۶ کار مستقل','', '| انجام | کار | یادداشت‌های مبدأ | موضوع | محل فعلی: چاپی / PDF | وضعیت |','|---|---|---|---|---|---|']
for x in a:
 loc='، '.join(x['current_printed_pages'])+' / '+('، '.join(x['current_pdf_pages']) or ('در نسخهٔ فعلی ندارد' if x.get('location_removed') else 'گزارش'))
 md.append(f"| {x['checkmark']} | [{x['id']}](#{x['id'].lower()}) | {', '.join(x['source_ids'])} | {x['title']} | {loc} | {x['status']} |")
md+=['','## شرح کارها و محل منبع','']
for x in a:
 loc='، '.join(x['current_printed_pages']);pdf='، '.join(x['current_pdf_pages']) or ('در نسخهٔ فعلی ندارد' if x.get('location_removed') else 'گزارش حاضر');src=f"{x['file']}:{x['line_start']}"
 source_url=x.get('source_url',f"{URL}/{x['file']}#L{x['line_start']}")
 source_caption='فایل پیش از حذف' if x.get('location_removed') else 'فایل فعلی'
 md += [f"<a name=\"{x['id'].lower()}\"></a>",'',f"### {x['id']} — {x['title']}",'',f"یادداشت‌ها: {', '.join(x['source_ids'])}. وضعیت: **{x['checkmark']} {x['status']}**.",'',f"محل فعلی: بخش {x['current_section']}؛ صفحهٔ چاپی {loc}؛ صفحهٔ PDF {pdf}. [{source_caption}]({source_url})، خطوط {x['line_start']} تا {x['line_end']}.",'','درخواست شناسایی‌شده: '+x['required_change'],'',('اقدام انجام‌شده: '+x['implementation']) if x.get('implementation') else ('علت تعویق: '+x['deferred_reason'] if x.get('deferred_reason') else 'هنوز به‌صورت کامل اجرا نشده است.'),'']
md+=['## پرونده‌های همراه','', '- [گزارش PDF](Comments_Audit_141.pdf) · [گزارش Word](Comments_Audit_141.docx)', '- [همهٔ ۲۴۹ ردیف و تطبیق‌ها](all_comments.html) · [CSV کامل](all_comments.csv)', '- [برنامهٔ ۴۶ کار به‌صورت JSON](action_plan.json) · [فهرست اصلی ورد به‌صورت JSON](source_inventory.json)', '- [یادداشت فنیِ فرمول‌های پایه — انتقال A31](../FLOW_BASE_FORMULATION_FA.md)', '- [یادداشت خانوادهٔ هندسی دیواره — انتقال A34 و A35](../WALL_GEOMETRY_SCOPE_FA.md)', '- [منشأ فایل‌ها و کنترل نسخه‌ها](provenance.json)', '- [وضعیت تیک‌ها](progress.json) · [محل اصطلاح‌های باقی‌مانده در متن فعلی](term_occurrences.csv)', '', 'علامت ✅ برای کار کامل‌شده و ❌ برای کار کامل‌نشده است؛ موارد نیمه‌انجام‌شده و موکول‌شده نیز تا تکمیل، ❌ می‌مانند. رنگ‌های متن پایان‌نامه مستقل از این وضعیت‌اند.']
(D/'README_FA.md').write_text('\n'.join(md)+'\n')
fields=['removed_from_current','source_revision','source_url','previous_file','previous_line_start','previous_line_end','previous_printed_pages','previous_pdf_pages','checkmark','completed','deferred_reason','implementation','id','kind','source_file','old_pdf_page','old_location','old_anchor','request','action_id','status','current_section','current_printed_pages','current_pdf_pages','current_file','current_line_start','current_line_end','mapping_confidence','interpretation','related_action','current_object','current_label']
with (D/'all_comments.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',lineterminator='\n');w.writeheader()
 for r in inv:w.writerow({k:'؛ '.join(map(str,v)) if isinstance(v,list) else v for k,v in r.items() if k in fields})
esc=html.escape
rows=[]
for r in inv:
 old=f"{r['source_file']} — PDF {r['old_pdf_page']}\n{r['old_location']}\n{r['old_anchor']}"
 current=f"بخش {r['current_section']}؛ چاپی {'، '.join(r['current_printed_pages'])}؛ PDF {'، '.join(r['current_pdf_pages'])}\n{r['current_file']}:{r['current_line_start']}–{r['current_line_end']}\n{r['mapping_confidence']}"
 if r.get('removed_from_current'):
  current='این موضع با اجرای A40 حذف شده و در نسخهٔ فعلی محل ندارد.\nمنبع پیش از حذف: '+r.get('source_url','')
 rows.append('<tr data-kind="'+esc(r['kind'])+'">'+''.join('<td>'+esc(str(v)).replace('\n','<br>')+'</td>' for v in [r['id'],r['kind'],old,r['request'],current,r.get('checkmark','')+' '+r['status'],r.get('action_id') or r.get('related_action',''),r['interpretation']+' '+r.get('implementation','')+' '+r.get('deferred_reason','')])+'</tr>')
htmltext='''<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>تطبیق ۲۴۹ کامنت با پایان‌نامهٔ ۱۴۱صفحه‌ای</title><style>body{font:15px/1.9 Tahoma,Arial,sans-serif;margin:24px;color:#213547}header{position:sticky;top:0;background:#fff;padding:12px;border-bottom:2px solid #27718a}input,select{font:inherit;padding:8px;margin:6px;border:1px solid #bbb;border-radius:4px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{border:1px solid #ccd4da;padding:9px;vertical-align:top}th{background:#e8f0f4}tr:nth-child(even){background:#f7f9fa}td:first-child{direction:ltr;white-space:nowrap}h1{font-size:23px}a{color:#176181}@media print{header{position:static}input,select{display:none}table{font-size:9px}}</style><header><h1>تطبیق کامنت‌ها با نسخهٔ ۱۴۱صفحه‌ای</h1><p>پیگیری اصلاحات؛ اصلاحات فوری تا مورد ۴۶ انجام شده‌اند؛ موارد ۲۰، ۲۲ و ۳۸ برای مرحلهٔ آخر مانده‌اند. نسخهٔ فعلی ۱۴۲ صفحه دارد. محل‌های «تطبیق مضمونی» محل مرتبط‌اند و وجود عین جملهٔ قدیمی را تأیید نمی‌کنند.</p><input id="q" placeholder="جست‌وجو در شناسه، موضوع، محل یا وضعیت" style="width:45%"><select id="kind"><option value="">همهٔ موارد</option><option>یادداشت</option><option>هایلایت</option><option>متن قرمز</option></select><strong id="count"></strong><p><a href="Comments_Audit_141.pdf">گزارش ۴۶ کار مستقل PDF</a> · <a href="all_comments.csv">دریافت CSV</a></p></header><table><thead><tr>'''+''.join('<th>'+v+'</th>' for v in ['شناسه','نوع','محل قدیمی','درخواست یا موضوع','محل در نسخهٔ فعلی','وضعیت','کار مرتبط','تفسیر و وابستگی'])+'''</tr></thead><tbody>'''+''.join(rows)+'''</tbody></table><script>const rows=[...document.querySelectorAll('tbody tr')];function filter(){let n=0;for(const r of rows){let ok=(!kind.value||r.dataset.kind===kind.value)&&r.textContent.includes(q.value);r.hidden=!ok;if(ok)n++}count.textContent=n+' مورد از '+rows.length}q.oninput=filter;kind.onchange=filter;filter()</script></html>'''
htmltext=htmltext.replace('۱۴۲',current_pages_fa)
(D/'all_comments.html').write_text(htmltext)
# Current terminology concordance, separate from the immutable historical inventory.
terms=['فیزیک‌آگاه','سن پرواز','ساعت','بذر']
term_rows=[]
for path in sorted([*(R/'chapters').glob('*.tex'),*(R/'front').glob('*.tex')]):
 for line_no,line in enumerate(path.read_text().splitlines(),1):
  for term in terms:
   if term in line:term_rows.append(dict(term=term,file=str(path.relative_to(R)),line=line_no,source=line))
with (D/'term_occurrences.csv').open('w',encoding='utf-8-sig',newline='') as stream:
 writer=csv.DictWriter(stream,fieldnames=['term','file','line','source'],lineterminator='\n')
 writer.writeheader();writer.writerows(term_rows)
# Editable Persian report, deliberately separate from the thesis.
doc=Document();style=doc.styles['Normal'];style.font.name='XB Niloofar';style.font.size=Pt(12)
style._element.rPr.rFonts.set(qn('w:cs'),'XB Niloofar')
def para(text,bold=False,color=None):
 p=doc.add_paragraph();pr=p._p.get_or_add_pPr();bi=OxmlElement('w:bidi');pr.append(bi);r=p.add_run(text);r.bold=bold
 if color:r.font.color.rgb=RGBColor.from_string(color)
 return p
para('پیگیری اصلاحات پایان‌نامه — تا مورد ۴۶',True)
for t in intro.split('\n\n'):para(t.strip())
para('نتیجهٔ دسته‌بندی',True)
for k,v in counts.items():para(f'{k}: {v}')
para('نکات تعیین‌کننده پیش از اجرا',True)
for t in notes.splitlines():para(t)
for x in a:
 c=category(x);color='18743A' if x.get('completed',False) else 'B62828'
 para(x['checkmark']+' '+x['id']+' — '+x['title'],True)
 para('مبدأ: '+', '.join(x['source_ids'])+' | وضعیت: '+x['status'],color=color)
 para('بخش '+x['current_section']+'؛ چاپی '+ '، '.join(x['current_printed_pages'])+'؛ PDF '+('، '.join(x['current_pdf_pages']) or ('در نسخهٔ فعلی ندارد' if x.get('location_removed') else 'گزارش حاضر')))
 para(x['file']+':'+str(x['line_start'])+'–'+str(x['line_end']))
 if x.get('source_revision'):para('نسخهٔ منبع پیش از حذف: '+x['source_revision'])
 para('درخواست شناسایی‌شده: '+x['required_change'])
 if x.get('implementation'):para('اقدام انجام‌شده: '+x['implementation'])
 if x.get('deferred_reason'):para('علت تعویق: '+x['deferred_reason'])
doc.save(D/'Comments_Audit_141.docx')
# LaTeX report uses the same bundled Persian typeface but has its own output.
def tex(s):
 out=''
 for c in s:
  if c in ['❌','✅']:
   out+=(r'{\color{red!65!black}$\times$}' if c=='❌' else r'{\color{green!40!black}$\checkmark$}');continue
  out+= {'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}.get(c,c)
 return out
preamble=r'''\documentclass[11pt,a4paper]{article}
\usepackage[margin=20mm]{geometry}
\usepackage{xcolor}
\usepackage{amssymb}
\usepackage{hyperref}
\usepackage{xepersian}
\settextfont[Path=styles/fonts/,Extension=.ttf,BoldFont=XB NiloofarBd]{XB Niloofar}
\setlatintextfont{DejaVu Serif}
\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=black}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\begin{document}
\begin{center}\Large\textbf{پیگیری اصلاحات پایان‌نامه — تا مورد ۴۶}\end{center}
'''
parts=[preamble]
for t in intro.split('\n\n'):parts.append(tex(t.strip()).replace('24cf6024',r'\lr{24cf6024}')+'\n'+r'\par')
parts.append(r'\section*{نتیجهٔ دسته‌بندی}')
for k,v in counts.items():parts.append(tex(f'{k.replace("✅ ","")}: {v}')+r'\par')
parts.append(r'\section*{نکات تعیین‌کننده پیش از اجرا}')
for t in notes.splitlines():parts.append(tex(t).replace('FEM',r'\lr{FEM}')+r'\par')
parts.append(r'\section*{۴۶ کار مستقل، با محل فعلی}')
for x in a:
 c=category(x);color='green!40!black' if x.get('completed',False) else 'red!65!black'
 parts.append(r'\par\medskip\noindent'+(r'{\color{green!40!black}$\checkmark$} ' if x.get('completed') else r'{\color{red!65!black}$\times$} ')+r'\textbf{\lr{'+x['id']+'} — '+tex(x['title'])+r'}\par')
 parts.append(r'مبدأ: \lr{'+tex(', '.join(x['source_ids']))+r'}؛ وضعیت: {\color{'+color+'}'+tex(x['status'])+r'}\par')
 parts.append(tex('بخش '+x['current_section']+'؛ صفحهٔ چاپی '+ '، '.join(x['current_printed_pages'])+'؛ PDF '+('، '.join(x['current_pdf_pages']) or ('در نسخهٔ فعلی ندارد' if x.get('location_removed') else 'گزارش حاضر'))).replace('PDF',r'\lr{PDF}')+r'\par')
 parts.append(r'{\small\lr{'+tex(x['file']+':'+str(x['line_start'])+'–'+str(x['line_end']))+r'}}\par')
 if x.get('source_revision'):parts.append('نسخهٔ منبع پیش از حذف: '+r'\lr{'+x['source_revision']+r'}\par')
 parts.append(tex('درخواست شناسایی‌شده: '+x['required_change']).replace('L-BFGS',r'\lr{L-BFGS}').replace('SOAP',r'\lr{SOAP}').replace('FEM',r'\lr{FEM}').replace('seed',r'\lr{seed}').replace('review draft',r'\lr{review draft}').replace('unsrtabbrv',r'\lr{unsrtabbrv}')+r'\par')
 if x.get('implementation'):parts.append(tex('اقدام انجام‌شده: '+x['implementation']).replace('FEM',r'\lr{FEM}').replace('seed',r'\lr{seed}').replace('review draft',r'\lr{review draft}')+r'\par')
 if x.get('deferred_reason'):parts.append(tex('علت تعویق: '+x['deferred_reason'])+r'\par')
parts.append(r'\end{document}')
(D/'Comments_Audit_141.tex').write_text('\n'.join(parts)+'\n')
# Provenance and an invariant that no tracked thesis content changed.
provenance=json.loads((D/'provenance.json').read_text())
provenance.setdefault('audit_thesis_changes',provenance.get('thesis_changes','none'))
provenance.setdefault('audit_verification',provenance.pop('verification',{}))
provenance.update(thesis_changes='Editorial corrections through A46, including removal of specified formation-result sections; numerical archives unchanged',report_scope='Progress through A46; A20,A22,A38 deferred to final stage; deleted locations retain historical links',current_thesis_pdf_sha256=hashlib.sha256((R/'thesis.pdf').read_bytes()).hexdigest(),current_thesis_pages=current_pages,completed_actions=[x['id'] for x in a if x.get('completed')],action_categories=dict(counts),current_report_scope='All quick editorial corrections through A46 completed; only A20,A22,A38 deferred. No numerical data or model changes.')
(D/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
print(dict(counts))
