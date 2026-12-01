# -*- coding: utf-8 -*-
"""核实鸟类科普/详情与管理员复核界面，并采集必要截图。"""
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
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = "http://localhost:4173"
API = "http://127.0.0.1:8000"
PROFILE = R / "outputs/final_research/chrome_check3"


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
    admin = login("admin", "admin123456")
    c = CDP(new_target()); await c.connect()
    try:
        await c.set_token(user)
        await c.nav(f"{BASE}/species", 4.0)
        txt = await c.js("document.body.innerText.slice(0,400)")
        print("  species page text:", (txt or "")[:300].replace("\n", " | "), flush=True)
        await c.shot("S20_species")
        # 进入第一个物种详情
        await c.js("""(() => {const el=[...document.querySelectorAll('.sp-card, .card, a, button')].find(x=>x.textContent.includes('查看')||x.className.includes('sp-card')); if(el){el.click();return true} return false})()""")
        await asyncio.sleep(3)
        await c.shot("S21_species_detail")
        print("  detail url:", await c.js("location.pathname"), flush=True)

        # 管理员复核
        await c.set_token(admin)
        hist = requests.get(f"{API}/api/recognition/history?page=1&page_size=1",
                            headers={"Authorization": f"Bearer {admin}"}, timeout=30).json()
        rows = hist.get("items") or hist.get("records") or []
        if rows:
            await c.nav(f"{BASE}/history", 4.0)
            await c.shot("S22_admin_history")
            # 点击列表中的“复核”按钮
            ok = await c.js("""(() => {const b=[...document.querySelectorAll('button')].find(x=>x.textContent.trim()==='复核'); if(b){b.click();return true} return false})()""")
            print("  click review:", ok, flush=True)
            await asyncio.sleep(2)
            await c.shot("S23_review_dialog")
    finally:
        try: await c.ws.close()
        except Exception: pass
        proc.terminate()
    print("done", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
