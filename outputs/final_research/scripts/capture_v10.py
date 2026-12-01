# -*- coding: utf-8 -*-
"""补采：长音频分段、声学指标、A42 单模型结果。"""
import asyncio
import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import requests
import websockets

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs/final_research/user_manual_v2.0/screenshots"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = "http://localhost:4173"
API = "http://127.0.0.1:8000"
PROFILE = R / "outputs/final_research/chrome_v2extra"
AUD = R / "outputs/final_research/demo_audio"


def login(u, p):
    return requests.post(f"{API}/api/auth/login", json={"username": u, "password": p}, timeout=30).json()["access_token"]


class CDP:
    def __init__(self, url):
        self.url = url; self.id = 0

    async def connect(self):
        self.ws = await websockets.connect(self.url, max_size=60_000_000)
        for m in ("Page.enable", "Runtime.enable", "DOM.enable"):
            await self.call(m)

    async def call(self, m, p=None):
        self.id += 1
        await self.ws.send(json.dumps({"id": self.id, "method": m, "params": p or {}}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == self.id:
                if "error" in msg: raise RuntimeError(msg["error"])
                return msg.get("result", {})

    async def js(self, expr):
        r = await self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        return r.get("result", {}).get("value")

    async def nav(self, url, w=3.0):
        await self.call("Page.navigate", {"url": url}); await asyncio.sleep(w)

    async def shot(self, n):
        r = await self.call("Page.captureScreenshot", {"format": "png"})
        (OUT / f"{n}.png").write_bytes(base64.b64decode(r["data"])); print("  saved", n, flush=True)

    async def set_token(self, t):
        await self.nav(f"{BASE}/login", 1.5)
        await self.js(f"localStorage.setItem('mb_token', {json.dumps(t)})")
        await self.call("Page.reload", {"ignoreCache": True}); await asyncio.sleep(2.5)

    async def upload(self, p):
        r = await self.call("Runtime.evaluate", {"expression": "document.querySelector('.recognize input[type=file]')", "objectGroup": "u"})
        await self.call("DOM.setFileInputFiles", {"files": [str(p)], "objectId": r["result"]["objectId"]})
        await asyncio.sleep(1.6)

    async def choose(self, text):
        await self.js("document.querySelector('.el-select__wrapper')?.click()")
        await asyncio.sleep(0.9)
        ok = await self.js(f"""(() => {{const items=[...document.querySelectorAll('.el-select-dropdown__item')];const el=items.find(x=>(x.textContent||'').includes({json.dumps(text)}));if(el){{el.click();return true}} return false}})()""")
        await asyncio.sleep(0.8); return ok

    async def run(self):
        return await self.js("""(() => {const b=[...document.querySelectorAll('button')].find(x=>x.textContent.includes('开始识别')); if(b){b.click();return true} return false})()""")

    async def wait_text(self, t, timeout=240):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if await self.js(f"document.body.innerText.includes({json.dumps(t)})"): return True
            await asyncio.sleep(1.0)
        return False

    async def scroll_text(self, text):
        await self.js(f"""(() => {{
            const els=[...document.querySelectorAll('h3, h4, .mb-card-title')];
            const el=els.find(e=>e.textContent.includes({json.dumps(text)}));
            if(el){{el.scrollIntoView({{block:'start'}});return true}} return false}})()""")
        await asyncio.sleep(1.0)


def new_target():
    req = urllib.request.Request("http://127.0.0.1:9223/json/new?url=about:blank", method="PUT")
    return json.loads(urllib.request.urlopen(req, timeout=10).read())["webSocketDebuggerUrl"]


async def main():
    proc = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=9223",
                             f"--user-data-dir={PROFILE}", "--window-size=1440,1000",
                             "--remote-allow-origins=*", "--hide-scrollbars", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(40):
        try:
            urllib.request.urlopen("http://127.0.0.1:9223/json/version", timeout=2); break
        except Exception: time.sleep(0.5)
    user = login("stage3_tester", "Stage3#test2026")
    c = CDP(new_target()); await c.connect()
    try:
        await c.set_token(user)
        # A42 单模型示例
        await c.nav(f"{BASE}/recognize", 3.0)
        await c.upload(AUD / "demo3_woosan.ogg")
        ok = await c.choose("V5-FA2-LNRF")
        print("  choose A42:", ok, flush=True)
        await c.run(); await c.wait_text("Top-5", 120); await asyncio.sleep(2)
        await c.js("document.querySelector('.hero')?.scrollIntoView({block:'start'})"); await asyncio.sleep(1)
        await c.shot("S07b_single_a42")

        # 长音频：结果 + 分段
        await c.nav(f"{BASE}/recognize", 3.0)
        await c.upload(AUD / "demo_long_houspa.ogg")
        await c.run(); await c.wait_text("Top-5", 180); await asyncio.sleep(2)
        await c.scroll_text("滑窗分段结果")
        await c.shot("S14_long_result")
        await c.scroll_text("音频特征")
        await c.js("""(() => {const b=[...document.querySelectorAll('button')].find(x=>x.textContent.trim()==='音频特征'); if(b){b.click();return true} return false})()""")
        await asyncio.sleep(3)
        await c.scroll_text("识别时间轴")
        await c.shot("S14b_long_segments")

        # 声学指标
        await c.js("""(() => {const t=[...document.querySelectorAll('.ac-title, .el-collapse-item__header')].find(x=>x.textContent.includes('声学指标')); if(t){t.click();return true} return false})()""")
        await asyncio.sleep(1.5)
        await c.js("document.querySelector('.ac')?.scrollIntoView({block:'start'})")
        await asyncio.sleep(1.0)
        await c.shot("S11_acoustics")
    finally:
        try: await c.ws.close()
        except Exception: pass
        proc.terminate()
    print("done", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
