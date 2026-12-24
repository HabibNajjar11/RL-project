import os, re
D = os.path.dirname(os.path.abspath(__file__)) + "/"
body = "\n".join(open(D + f).read() for f in ("he1.html", "he2.html", "he3.html"))
toc, n = [], 0
def tag(m):
    global n
    n += 1
    lvl, txt = m.group(1), m.group(2)
    toc.append((lvl, txt, f"s{n}"))
    return f'<h{lvl} id="s{n}">{txt}</h{lvl}>'
body = re.sub(r"<h([12])>(.*?)</h\1>", tag, body)
toc_html = "\n".join(f'<div class="toc{l}"><a href="#{a}">{t}</a></div>' for l, t, a in toc)
html = f'''<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8">
<title>מדריך לפרויקט — מינון כימותרפיה בלמידת חיזוק</title><style>
  @page {{ size: A4; margin: 0.9in 0.85in; }}
  html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  body {{ font-family:"Arial Hebrew",Arial,sans-serif; font-size:12pt; line-height:1.75; color:#15202b; margin:0; }}
  .en {{ direction:ltr; display:inline-block; unicode-bidi:embed; }}
  h1 {{ font-size:19pt; margin:26pt 0 10pt; padding-bottom:5pt; border-bottom:2.5px solid #1f618d;
       color:#15395b; break-before:page; break-after:avoid; }}
  h1:first-of-type {{ break-before:auto; }}
  h2 {{ font-size:14.5pt; margin:18pt 0 6pt; color:#1f618d; break-after:avoid; }}
  p {{ margin:0 0 9pt; }}  ul,ol {{ margin:0 0 10pt; padding-right:20pt; }}  li {{ margin-bottom:5pt; }}
  table {{ border-collapse:collapse; width:100%; font-size:11pt; line-height:1.4; margin:6pt 0 12pt; }}
  tr {{ break-inside:avoid; }}
  th,td {{ border-bottom:1px solid #ccd; padding:4pt 7pt; text-align:right; vertical-align:top; }}
  th {{ border-bottom:2px solid #15395b; background:#eef3f8; }}
  tr.hl td {{ background:#e8f5ee; font-weight:bold; }}  tr.ref td {{ color:#566; font-style:italic; }}
  .box {{ background:#eef3f8; border-right:4px solid #1f618d; border-radius:4px; padding:9pt 13pt;
          margin:10pt 0 13pt; break-inside:avoid; }}
  .qa {{ background:#f3f8f0; border-right:4px solid #1e8449; border-radius:4px; padding:9pt 13pt; margin:7pt 0 10pt; }}
  .eq {{ text-align:center; background:#f6f7f9; border-radius:5px; padding:9pt; margin:9pt 0; font-size:12.5pt; direction:ltr; }}
  .cover {{ text-align:center; padding-top:180pt; break-after:page; }}
  .cover h1 {{ border:none; font-size:27pt; break-before:auto; margin-bottom:6pt; }}
  .cover p {{ font-size:14pt; color:#456; }}
  .toc1 {{ font-weight:bold; margin-top:9pt; font-size:12.5pt; }}
  .toc2 {{ margin-right:16pt; font-size:11.5pt; color:#345; }}
  a {{ color:inherit; text-decoration:none; }}
</style></head><body>
<div class="cover">
  <h1>מינון כימותרפיה מותאם אישית<br>בעזרת למידת חיזוק</h1>
  <p>מדריך מלא לפרויקט — מאפס</p>
  <p style="margin-top:34pt">חביב נג'אר · ליאור ליהובצ'קי · אופיר אסף</p>
  <p>מבוא ללמידת חיזוק · ד"ר טדי לזבניק</p>
  <p style="margin-top:26pt; font-size:11.5pt; color:#678">מה זה למידת חיזוק, מה עושה כל אלגוריתם,<br>
  מה בדיוק עשינו, מה יצא, ואיך לענות על שאלות.</p>
</div>
<h1 style="break-before:auto">תוכן העניינים</h1>
{toc_html}
{body}
</body></html>'''
open(D + "he_guide.html", "w").write(html)
print("sections:", n)
