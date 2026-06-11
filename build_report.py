"""把 report/分析报告.md 渲染成 HTML 与 PDF

流程：Markdown -> HTML（表格/代码）-> 图片转 base64 内嵌 -> 套用中文 CSS 模板
      -> 写出 report/分析报告.html -> 用 Playwright(Chromium) 打印为 report/分析报告.pdf。

依赖：markdown、playwright(+chromium)。
用法：py -3.12 build_report.py
"""
import base64
import mimetypes
import re
import pathlib

import markdown

ROOT = pathlib.Path(__file__).resolve().parent
REPORT_DIR = ROOT / "report"
MD = REPORT_DIR / "分析报告.md"
HTML = REPORT_DIR / "分析报告.html"
PDF = REPORT_DIR / "分析报告.pdf"

CSS = """
@page { size: A4; margin: 18mm 16mm; }
* { box-sizing: border-box; }
body {
  font-family: "Microsoft YaHei", "微软雅黑", "PingFang SC", sans-serif;
  font-size: 11.5pt; line-height: 1.7; color: #1a1a1a; max-width: 860px;
  margin: 0 auto; padding: 8px 4px;
}
h1 { font-size: 21pt; color: #137a3e; border-bottom: 3px solid #1DB954; padding-bottom: 8px; }
h2 { font-size: 16pt; color: #137a3e; border-left: 5px solid #1DB954; padding-left: 10px;
     margin-top: 26px; page-break-after: avoid; }
h3 { font-size: 13pt; color: #222; margin-top: 18px; page-break-after: avoid; }
h4 { font-size: 11.5pt; color: #444; page-break-after: avoid; }
p, li { text-align: justify; }
blockquote { background: #f3faf5; border-left: 4px solid #1DB954; margin: 12px 0;
             padding: 8px 14px; color: #234; border-radius: 0 6px 6px 0; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 10.5pt;
        page-break-inside: avoid; }
th, td { border: 1px solid #cfd8dc; padding: 6px 9px; text-align: left; vertical-align: top; }
th { background: #e8f6ee; font-weight: 600; }
tr:nth-child(even) td { background: #fafdfb; }
img { max-width: 100%; height: auto; display: block; margin: 12px auto;
      border: 1px solid #e2e8ec; border-radius: 4px; page-break-inside: avoid; }
code { background: #eef2f4; padding: 1px 5px; border-radius: 4px;
       font-family: Consolas, "Courier New", monospace; font-size: 0.92em; }
hr { border: none; border-top: 1px solid #dde4e8; margin: 22px 0; }
strong { color: #0d4d27; }
"""

TEMPLATE = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>Spotify 流行度分析报告</title><style>{css}</style></head>
<body>{body}</body></html>"""


def embed_images(html: str) -> str:
    """把 <img src="相对路径.png"> 替换为 base64 data URI，使 HTML/PDF 自包含。"""
    def repl(m):
        src = m.group(1)
        path = (ROOT / src).resolve()
        if not path.exists():
            print(f"[warn] 图片缺失，跳过: {src}")
            return m.group(0)
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:{mime};base64,{data}"'
    return re.sub(r'src="([^"]+\.(?:png|jpg|jpeg|gif))"', repl, html)


def main():
    assert MD.exists(), f"找不到 {MD}"
    text = MD.read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    body = embed_images(body)
    html = TEMPLATE.format(css=CSS, body=body)
    HTML.write_text(html, encoding="utf-8")
    print(f"[ok] HTML -> {HTML}  ({len(html)//1024} KB)")

    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.set_content(html, wait_until="networkidle")
            page.pdf(path=str(PDF), format="A4", print_background=True,
                     margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"})
            browser.close()
        print(f"[ok] PDF  -> {PDF}  ({PDF.stat().st_size//1024} KB)")
    except Exception as e:
        print(f"[warn] PDF 渲染失败（HTML 已生成，可用浏览器打印为 PDF）：{e!r}")


if __name__ == "__main__":
    main()
