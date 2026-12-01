# -*- coding: utf-8 -*-
"""V2 手册截图采集：高置信演示音频、五模型比较、长音频、特征分区、管理页。"""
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
OUT = R / "outputs" / "final_research" / "user_manual_v2.0" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = "http://localhost:4173"
API = "http://127.0.0.1:8000"
PROFILE = Path(r"D:\Projects\MambaBird\outputs\final_research\chrome_v2shots")
AUD = R / "outputs/final_research/demo_audio"


def login(u, p):
    return requests.post(f"{API}/api/auth/login", json={"username": u, "password": p}, timeout=30).json()["access_token"]


class CDP:
    def __init__(self, url):
        self.url = url
        self.id = 0

    async def connect(self):
        self.ws = await websockets.connect(self.url, max_size=60_000_000)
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

    async def nav(self, url, wait=3.0):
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
        r = await self.call("Runtime.evaluate", {"expression": "document.querySelector('.recognize input[type=file]')",
                                                 "objectGroup": "u"})
        oid = r.get("result", {}).get("objectId")
        await self.call("DOM.setFileInputFiles", {"files": [str(path)], "objectId": oid})
        await asyncio.sleep(1.6)

    async def click(self, text, selector="button, .el-radio-button__inner, .el-select, .el-menu-item, a, span"):
        js = f"""(() => {{
            const els=[...document.querySelectorAll({json.dumps(selector)})];
            const el=els.find(e=>(e.textContent||'').trim().includes({json.dumps(text)}));
            if(el){{el.click();return true}} return false}})()"""
        return await self.js(js)

    async def run(self):
        return await self.js("""(() => {const b=[...document.querySelectorAll('button')].find(x=>x.textContent.includes('开始识别')); if(b){b.click();return true} return false})()""")

    async def wait_text(self, text, timeout=180):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if await self.js(f"document.body.innerText.includes({json.dumps(text)})"):
                return True
            await asyncio.sleep(1.0)
        return False

    async def scroll_el(self, sel, block="start"):
        await self.js(f"document.querySelector({json.dumps(sel)})?.scrollIntoView({{block:{json.dumps(block)}}})")
        await asyncio.sleep(1.0)

    async def scroll_y(self, y):
        await self.js(f"window.scrollTo(0,{y})")
        await asyncio.sleep(0.8)

    async def choose_single(self, text):
        await self.click("", selector=".el-select") if False else None
        await self.js("document.querySelector('.el-select')?.click()")
        await asyncio.sleep(1.0)
        ok = await self.js(f"""(() => {{
            const items=[...document.querySelectorAll('.el-select-dropdown__item')];
            const el=items.find(x=>(x.textContent||'').includes({json.dumps(text)}));
            if(el){{el.click();return true}} return false}})()""")
        await asyncio.sleep(0.8)
        return ok

    async def add_multi(self, text):
        await self.js("document.querySelector('.el-select')?.click()")
        await asyncio.sleep(0.8)
        ok = await self.js(f"""(() => {{
            const items=[...document.querySelectorAll('.el-select-dropdown__item')];
            const el=items.find(x=>(x.textContent||'').includes({json.dumps(text)}) && !x.classList.contains('is-selected'));
            if(el){{el.click();return true}} return false}})()""")
        await asyncio.sleep(0.8)
        return ok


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
    admin = login("admin", "admin123456")
    c = CDP(new_target())
    await c.connect()
    try:
        # 登录/概览
        await c.nav(f"{BASE}/login", 3.0)
        await c.js("localStorage.removeItem('mb_token')")
        await c.nav(f"{BASE}/login", 2.5)
        await c.shot("S01_login")
        await c.set_token(user)
        await c.nav(f"{BASE}/overview", 3.0)
        await c.shot("S02_dashboard")

        # 上传 + 单模型（B42）
        await c.nav(f"{BASE}/recognize", 3.0)
        await c.shot("S03_recognize")
        await c.upload(AUD / "demo1_rorpar.ogg")
        await c.shot("S04_upload")
        await c.run()
        await c.wait_text("Top-5", 120)
        await asyncio.sleep(2.0)
        await c.scroll_el(".hero")
        await c.shot("S05_single_b42")
        await c.scroll_y(1200)
        await c.shot("S06_single_segments")

        # 切换到 Perch-MLP 再识别
        await c.scroll_y(0)
        ok = await c.choose_single("Perch-MLP")
        print("  switch perch:", ok, flush=True)
        await asyncio.sleep(1.0)
        await c.run()
        await c.wait_text("Top-5", 120)
        await asyncio.sleep(2.0)
        await c.scroll_el(".hero")
        await c.shot("S07_single_perch")

        # 音频特征：波形 / 频谱 / RMS / 分段
        await c.scroll_y(0)
        await c.click("音频特征")
        await asyncio.sleep(3.0)
        await c.scroll_y(600)
        await c.shot("S08_waveform")
        await c.scroll_el(".spectrum")
        await c.shot("S09_stft")
        await c.js("""(() => {const b=[...document.querySelectorAll('.el-radio-button__inner')].find(x=>x.textContent.includes('Log-Mel')); if(b){b.click();return true} return false})()""")
        await asyncio.sleep(2.5)
        await c.shot("S10_logmel")
        await c.scroll_el(".acoustics") if False else await c.scroll_y(2400)
        await c.shot("S11_acoustics")

        # 多模型：五模型（demo2_comsan）
        await c.nav(f"{BASE}/recognize", 3.0)
        await c.upload(AUD / "demo2_comsan.ogg")
        await c.js("""(() => {const b=[...document.querySelectorAll('.el-radio-button__inner')].find(x=>x.textContent.includes('多模型')); if(b){b.click();return true} return false})()""")
        await asyncio.sleep(1.2)
        # 默认 B42；逐个添加其余 4 个
        for txt in ("M0", "A42", "Perch", "Fusion"):
            ok = await c.add_multi(txt)
            print("  add", txt, ok, flush=True)
            await asyncio.sleep(0.5)
        chips = await c.js("document.querySelectorAll('.el-select .el-tag').length")
        print("  chips:", chips, flush=True)
        await c.js("document.body.click()")
        await asyncio.sleep(0.8)
        await c.shot("S12_multi_select")
        await c.run()
        await c.wait_text("多模型对比", 300)
        await asyncio.sleep(2.0)
        await c.scroll_el(".result-container")
        await c.shot("S13_multi_result")

        # 长音频（46 s）
        await c.nav(f"{BASE}/recognize", 3.0)
        await c.upload(AUD / "demo_long_houspa.ogg")
        await c.run()
        await c.wait_text("Top-5", 180)
        await asyncio.sleep(2.0)
        await c.scroll_y(1200)
        await c.shot("S14_long_segments")

        # 历史 / 详情 / 管理
        await c.nav(f"{BASE}/history", 3.0)
        await c.shot("S15_history")
        hist = requests.get(f"{API}/api/recognition/history?page=1&page_size=1",
                            headers={"Authorization": f"Bearer {user}"}, timeout=30).json()
        rows = hist.get("items") or hist.get("records") or []
        if rows:
            await c.nav(f"{BASE}/history?open={rows[0]['id']}", 4.0)
            await c.shot("S16_detail")
        await c.set_token(admin)
        await c.nav(f"{BASE}/admin/users", 3.5)
        await c.shot("S17_users")
        await c.nav(f"{BASE}/admin/devices", 3.5)
        await c.shot("S18_devices")

        # 错误提示
        bad = AUD / "bad.txt"
        bad.write_text("not audio", encoding="utf-8")
        await c.set_token(user)
        await c.nav(f"{BASE}/recognize", 2.5)
        await c.upload(bad)
        await c.run()
        await asyncio.sleep(2.0)
        await c.shot("S19_error")
    finally:
        try:
            await c.ws.close()
        except Exception:
            pass
        proc.terminate()
    print("done", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
