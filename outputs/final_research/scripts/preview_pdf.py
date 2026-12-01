# -*- coding: utf-8 -*-
"""用 Chrome 渲染 PDF 首页并截图，检查排版。"""
import asyncio
import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PDF = Path(r"D:\Projects\MambaBird\outputs\final_research\user_manual_v1.0\MambaBird_V1.0_用户手册.pdf")
OUT = PDF.parent / "preview_pages"
OUT.mkdir(parents=True, exist_ok=True)
PROFILE = Path(r"D:\Projects\MambaBird\outputs\final_research\chrome_pdf")


async def main():
    proc = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=9224",
                             f"--user-data-dir={PROFILE}", "--window-size=1200,1600",
                             "--remote-allow-origins=*", "--hide-scrollbars",
                             "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(40):
        try:
            urllib.request.urlopen("http://127.0.0.1:9224/json/version", timeout=2)
            break
        except Exception:
            time.sleep(0.5)
    req = urllib.request.Request("http://127.0.0.1:9224/json/new?url=about:blank", method="PUT")
    ws_url = json.loads(urllib.request.urlopen(req, timeout=10).read())["webSocketDebuggerUrl"]
    import websockets
    ws = await websockets.connect(ws_url, max_size=50_000_000)
    i = 0

    async def call(method, params=None):
        nonlocal i
        i += 1
        await ws.send(json.dumps({"id": i, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("id") == i:
                return msg.get("result", {})

    await call("Page.enable")
    await call("Page.navigate", {"url": PDF.as_uri()})
    await asyncio.sleep(5)
    r = await call("Page.captureScreenshot", {"format": "png"})
    (OUT / "pdf_first_page.png").write_bytes(base64.b64decode(r["data"]))
    print("saved", OUT / "pdf_first_page.png")
    await ws.close()
    proc.terminate()


asyncio.run(main())
