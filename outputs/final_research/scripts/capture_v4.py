# -*- coding: utf-8 -*-
"""补采多模型比较：3 个模型 + 对比表截图。"""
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
OUT = R / "outputs" / "final_research" / "user_manual_v1.0" / "screenshots"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = "http://localhost:4173"
API = "http://127.0.0.1:8000"
PROFILE = Path(r"D:\Projects\MambaBird\outputs\final_research\chrome_profile4")
AUDIO = R / "outputs/final_research/test_audio/sample_20s.wav"


def login(u, p):
    return requests.post(f"{API}/api/auth/login", json={"username": u, "password": p}, timeout=30).json()["access_token"]


class CDP:
    def __init__(self, url):
        self.url = url
        self.id = 0

    async def connect(self):
        self.ws = await websockets.connect(self.url, max_size=50_000_000)
        for m in ("Page.enable", "Runtime.enable", "DOM.enable"):
            await self.call(m)

    async def call(self, method, params=None):
        self.id += 1
        await self.ws.send(json.dumps({"id": self.id, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == self.id:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    async def js(self, expr):
        r = await self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        return r.get("result", {}).get("value")

    async def nav(self, url, wait=2.5):
        await self.call("Page.navigate", {"url": url})
        await asyncio.sleep(wait)

    async def shot(self, name):
        r = await self.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        (OUT / f"{name}.png").write_bytes(base64.b64decode(r["data"]))
        print("  saved", name, flush=True)

    async def set_token(self, token):
        await self.nav(f"{BASE}/login", 1.5)
        await self.js(f"localStorage.setItem('mb_token', {json.dumps(token)})")
        await self.call("Page.reload", {"ignoreCache": True})
        await asyncio.sleep(2.5)

    async def upload(self, path):
        r = await self.call("Runtime.evaluate", {
            "expression": "document.querySelector('.recognize input[type=file]')", "objectGroup": "u"})
        oid = r.get("result", {}).get("objectId")
        await self.call("DOM.setFileInputFiles", {"files": [str(path)], "objectId": oid})
        await asyncio.sleep(1.5)

    async def add_model(self, text):
        await self.js("""(() => {const s=document.querySelector('.el-select'); if(s){s.click();return true} return false})()""")
        await asyncio.sleep(1.0)
        r = await self.js(f"""(() => {{
            const items=[...document.querySelectorAll('.el-select-dropdown__item')];
            const el=items.find(x=>(x.textContent||'').includes({json.dumps(text)}));
            if(el){{el.click();return true}} return false}})()""")
        await asyncio.sleep(1.0)
        await c_js_close()
        return r


async def c_js_close():
    pass


def new_target():
    req = urllib.request.Request("http://127.0.0.1:9223/json/new?url=about:blank", method="PUT")
    return json.loads(urllib.request.urlopen(req, timeout=10).read())["webSocketDebuggerUrl"]


async def main():
    proc = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=9223",
                             f"--user-data-dir={PROFILE}", "--window-size=1440,1000",
                             "--remote-allow-origins=*", "--hide-scrollbars",
                             "--force-device-scale-factor=1", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(40):
        try:
            urllib.request.urlopen("http://127.0.0.1:9223/json/version", timeout=2)
            break
        except Exception:
            time.sleep(0.5)
    user = login("stage3_tester", "Stage3#test2026")
    c = CDP(new_target())
    await c.connect()
    try:
        await c.set_token(user)
        await c.nav(f"{BASE}/recognize", 3.0)
        await c.upload(AUDIO)
        await c.js("""(() => {const b=[...document.querySelectorAll('.el-radio-button__inner')].find(x=>x.textContent.includes('多模型')); if(b){b.click();return true} return false})()""")
        await asyncio.sleep(1.2)
        # 逐个添加（每次重新展开下拉）
        for txt in ("Perch", "Fusion"):
            await c.js("""(() => {const s=document.querySelector('.el-select'); if(s){s.click();return true} return false})()""")
            await asyncio.sleep(1.0)
            ok = await c.js(f"""(() => {{
                const items=[...document.querySelectorAll('.el-select-dropdown__item')];
                const el=items.find(x=>(x.textContent||'').includes({json.dumps(txt)}));
                if(el){{el.click();return true}} return false}})()""")
            print("  add", txt, ok, flush=True)
            await asyncio.sleep(1.0)
            await c.js("document.body.click()")
            await asyncio.sleep(0.8)
        chips = await c.js("document.querySelectorAll('.el-select .el-tag').length")
        print("  chips:", chips, flush=True)
        await c.shot("F07_multi_select")
        await c.js("""(() => {const b=[...document.querySelectorAll('button')].find(x=>x.textContent.includes('开始识别')); if(b){b.click();return true} return false})()""")
        t0 = time.time()
        ok = False
        while time.time() - t0 < 240:
            if await c.js("document.body.innerText.includes('多模型对比')"):
                ok = True
                break
            await asyncio.sleep(1.5)
        print("  compare shown:", ok, flush=True)
        await asyncio.sleep(2.0)
        await c.js("document.querySelector('.result-container')?.scrollIntoView({block:'start'})")
        await asyncio.sleep(1.2)
        await c.shot("F08_multi_result")
    finally:
        try:
            await c.ws.close()
        except Exception:
            pass
        proc.terminate()
    print("done", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
