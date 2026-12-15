"""Export the Markdown manuscript to PDF through a dedicated headless Chromium process."""
import argparse,html,re,shutil,subprocess,tempfile
from pathlib import Path
import markdown

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--chrome');args=ap.parse_args()
    root=Path(__file__).resolve().parent
    source=(root/'paper/final_report.md').read_text(encoding='utf8')
    title=re.search(r'^title: "(.*)"$',source,re.M).group(1)
    body=re.sub(r'^---\s*\n.*?\n---\s*\n','',source,count=1,flags=re.S)
    rendered=markdown.markdown(body,extensions=['tables','sane_lists'])
    style='''@page {size:A4; margin:19mm;} body {font-family:"Times New Roman",serif;
    font-size:10.3pt;line-height:1.3;color:#111;} h1 {font-size:15pt;text-align:center;
    line-height:1.35;margin:0 0 7pt;} h2 {font-size:11.5pt;margin:12pt 0 3pt;
    border-bottom:.5pt solid #999;break-after:avoid;} h3 {font-size:10.6pt;margin:9pt 0 3pt;
    break-after:avoid;} p {margin:0 0 5pt;text-align:justify;} table {border-collapse:collapse;
    width:100%;margin:7pt 0;font-size:9.19pt;} th,td {padding:4pt 5pt;border-bottom:.5pt solid #ccc;
    text-align:left;vertical-align:top;} thead {display:table-header-group;} tr {break-inside:avoid;}
    code {font-family:Consolas,monospace;font-size:8.6pt;overflow-wrap:anywhere;}
    a {color:inherit;text-decoration:none;} ul {margin:4pt 0;padding-left:17pt;}
    li {margin-bottom:3pt;} body > p:nth-of-type(-n+3) {text-align:left;}'''
    # Keep the manuscript title visible, as in the retained PDF.
    page='<!doctype html><html><head><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>'+style+'</style></head><body><h1>'+html.escape(title)+'</h1>'+rendered+'</body></html>'
    temp=Path(tempfile.mkdtemp(prefix='far-report-'))
    doc=temp/'report.html';doc.write_text(page,encoding='utf8')
    chrome=args.chrome or shutil.which('google-chrome') or shutil.which('chromium')
    if not chrome:
        candidate=Path('C:/Program Files/Google/Chrome/Application/chrome.exe')
        if candidate.exists():chrome=str(candidate)
    if not chrome:raise SystemExit('Pass --chrome with an installed Chrome/Chromium executable path.')
    target=root/'paper/final_report.pdf'
    subprocess.run([chrome,'--headless','--disable-gpu','--no-first-run','--no-default-browser-check',
        '--user-data-dir='+str(temp/'profile'),'--no-pdf-header-footer','--print-to-pdf='+str(target),doc.as_uri()],
        check=True,capture_output=True,timeout=90,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if not target.is_file() or target.stat().st_size==0:raise RuntimeError('PDF export failed')
    print(target)

if __name__=='__main__':main()
