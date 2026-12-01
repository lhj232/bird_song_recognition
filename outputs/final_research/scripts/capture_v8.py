# -*- coding: utf-8 -*-
"""键盘导航选择五个模型并截图。"""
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
PROFILE = R / "outputs/final_research/chrome_v2kbd"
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

    async def call(self, m, p=None):
        self.id += 1
        await self.ws.send(json.dumps({"id": self.id, "method": m, "params": p or {}}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == self.id:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    async def js(self, expr):
        r = await self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        return r.get("result", {}).get("value")

    async def nav(self, url, w=3.0):
        await self.call("Page.navigate", {"url": url})
        await asyncio.sleep(w)

    async def shot(self, n):
        r = await self.call("Page.captureScreenshot", {"format": "png"})
        (OUT / f"{n}.png").write_bytes(base64.b64decode(r["data"]))
        print("  saved", n, flush=True)

    async def set_token(self, t):
        await self.nav(f"{BASE}/login", 1.5)
        await self.js(f"localStorage.setItem('mb_token', {json.dumps(t)})")
        await self.call("Page.reload", {"ignoreCache": True})
        await asyncio.sleep(2.5)

    async def upload(self, p):
        r = await self.call("Runtime.evaluate", {"expression": "document.querySelector('.recognize input[type=file]')",
                                                 "objectGroup": "u"})
        await self.call("DOM.setFileInputFiles", {"files": [str(p)], "objectId": r["result"]["objectId"]})
        await asyncio.sleep(1.6)

    async def key(self, code, key, vk):
        await self.call("Input.dispatchKeyEvent", {"type": "rawKeyDown", "windowsVirtualKeyCode": vk, "code": code, "key": key})
        await self.call("Input.dispatchKeyEvent", {"type": "keyUp", "windowsVirtualKeyCode": vk, "code": code, "key": key})
        await asyncio.sleep(0.45)

    async def wait_text(self, t, timeout=300):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if await self.js(f"document.body.innerText.includes({json.dumps(t)})"):
                return True
            await asyncio.sleep(1.0)
        return False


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
        await c.upload(AUD / "demo2_comsan.ogg")
        await c.js("""(() => {const b=[...document.querySelectorAll('.el-radio-button__inner')].find(x=>x.textContent.includes('多模型')); if(b){b.click();return true} return false})()""")
        await asyncio.sleep(1.2)
        # 点击选择框获得焦点并打开下拉
        await c.js("""(() => {const w=document.querySelector('.el-select__wrapper'); if(w){w.click();return true} return false})()""")
        await asyncio.sleep(1.0)
        # 键盘：A42, M0, 跳过 B42, Perch, Fusion
        seq = [("ArrowDown", "ArrowDown", 40), ("Enter", "Enter", 13),
               ("ArrowDown", "ArrowDown", 40), ("Enter", "Enter", 13),
               ("ArrowDown", "ArrowDown", 40), ("ArrowDown", "ArrowDown", 40),
               ("Enter", "Enter", 13),
               ("ArrowDown", "ArrowDown", 40), ("Enter", "Enter", 13),
               ("Escape", "Escape", 27)]
        for code, key, vk in seq:
            await c.key(code, key, vk)
        await asyncio.sleep(1.0)
        chips = await c.js("document.querySelectorAll('.el-select .el-tag').length")
        print("  chips:", chips, flush=True)
        await c.shot("S12_multi_select")
        await c.js("""(() => {const b=[...document.querySelectorAll('button')].find(x=>x.textContent.includes('开始识别')); if(b){b.click();return true} return false})()""")
        ok = await c.wait_text("多模型对比", 360)
        print("  compare:", ok, flush=True)
        await asyncio.sleep(2.5)
        await c.js("document.querySelector('.result-container')?.scrollIntoView({block:'start'})")
        await asyncio.sleep(1.2)
        await c.shot("S13_multi_result")
    finally:
        try:
            await c.ws.close()
        except Exception:
            pass
        proc.terminate()
    print("done", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
