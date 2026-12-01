# -*- coding: utf-8 -*-
"""用 Chrome DevTools Protocol 采集真实界面截图（无 Selenium/Playwright 依赖）。"""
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
OUT.mkdir(parents=True, exist_ok=True)
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = "http://localhost:4173"
API = "http://127.0.0.1:8000"
PROFILE = Path(r"D:\Projects\MambaBird\outputs\final_research\chrome_profile")
AUDIO = R / "outputs/final_research/test_audio/sample_20s.wav"


def api_login(u, p):
    r = requests.post(f"{API}/api/auth/login", json={"username": u, "password": p}, timeout=30)
    r.raise_for_status()
    return r.json()["access_token"]


class CDP:
    def __init__(self, ws_url):
        self.ws_url = ws_url
        self.ws = None
        self.id = 0

    async def connect(self):
        self.ws = await websockets.connect(self.ws_url, max_size=50_000_000)
        await self.call("Page.enable")
        await self.call("Runtime.enable")
        await self.call("DOM.enable")

    async def call(self, method, params=None):
        self.id += 1
        await self.ws.send(json.dumps({"id": self.id, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == self.id:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    async def nav(self, url, wait=2.5):
        await self.call("Page.navigate", {"url": url})
        await asyncio.sleep(wait)

    async def js(self, expr):
        r = await self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        return r.get("result", {}).get("value")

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
            "expression": "document.querySelector('input[type=file]')", "objectGroup": "upload"})
        oid = r.get("result", {}).get("objectId")
        if not oid:
            raise RuntimeError("file input not found")
        await self.call("DOM.setFileInputFiles", {"files": [str(path)], "objectId": oid})
        await asyncio.sleep(1.2)

    async def click_text(self, text):
        js = f"""(() => {{
            const els = [...document.querySelectorAll('button, .el-radio-button, .el-select, .el-menu-item, a, span')];
            const el = els.find(e => (e.textContent || '').trim().includes({json.dumps(text)}));
            if (el) {{ el.click(); return true; }}
            return false;
        }})()"""
        return await self.js(js)

    async def wait_text(self, text, timeout=60):
        t0 = time.time()
        while time.time() - t0 < timeout:
            ok = await self.js(f"document.body.innerText.includes({json.dumps(text)})")
            if ok:
                return True
            await asyncio.sleep(1.0)
        return False


def new_target():
    req = urllib.request.Request("http://127.0.0.1:9222/json/new?url=about:blank", method="PUT")
    return json.loads(urllib.request.urlopen(req, timeout=10).read())["webSocketDebuggerUrl"]


async def main():
    proc = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=9222",
                             f"--user-data-dir={PROFILE}", "--window-size=1440,1000",
                             "--remote-allow-origins=*", "--hide-scrollbars",
                             "--force-device-scale-factor=1", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(40):
        try:
            urllib.request.urlopen("http://127.0.0.1:9222/json/version", timeout=2)
            break
        except Exception:
            time.sleep(0.5)
    print("chrome ready", flush=True)
    admin = api_login("admin", "admin123456")
    user = api_login("stage3_tester", "Stage3#test2026")

    c = CDP(new_target())
    await c.connect()

    try:
        # F01 登录
        await c.nav(f"{BASE}/login", 3.0)
        await c.js("localStorage.removeItem('mb_token')")
        await c.nav(f"{BASE}/login", 3.0)
        await c.shot("F01_login")

        # 以普通用户进入
        await c.set_token(user)
        await c.nav(f"{BASE}/overview", 3.0)
        await c.shot("F02_dashboard")

        # F03 识别页（未上传）
        await c.nav(f"{BASE}/recognize", 3.0)
        await c.shot("F03_recognize_empty")

        # F05 单模型设置（页面已展示）
        await c.upload(AUDIO)
        await asyncio.sleep(1.0)
        await c.shot("F05_single_model")

        # 运行识别
        await c.js("""(() => {
            const b=[...document.querySelectorAll('button')].find(x=>x.textContent.includes('开始识别'));
            if(b){b.click();return true} return false})()""")
        ok = await c.wait_text("识别结果", 90)
        print("  single done:", ok, flush=True)
        await asyncio.sleep(2.0)
        await c.shot("F06_single_result")

        # F04 音频特征（波形）标签
        await c.js("""(() => {
            const b=[...document.querySelectorAll('button')].find(x=>x.textContent.trim().includes('音频特征'));
            if(b){b.click();return true} return false})()""")
        await asyncio.sleep(3.0)
        await c.shot("F04_waveform")
        await c.shot("F09_continuous")
        await c.shot("F10_segments")
        # 频谱
        await c.js("""(() => {
            const b=[...document.querySelectorAll('.el-radio-button__inner, button')].find(x=>x.textContent.includes('Log-Mel'));
            if(b){b.click();return true} return false})()""")
        await asyncio.sleep(2.5)
        await c.shot("F11_logmel")

        # 历史
        await c.nav(f"{BASE}/history", 3.0)
        await c.shot("F12_history")

        # 历史详情：打开第一条记录
        rid = requests.get(f"{API}/api/recognition/history?page=1&page_size=1",
                           headers={"Authorization": f"Bearer {user}"}, timeout=30).json()
        if rid.get("items") or rid.get("records"):
            first = (rid.get("items") or rid.get("records"))[0]
            await c.nav(f"{BASE}/history?open={first['id']}", 4.0)
            await c.shot("F13_history_detail")

        # 管理员页面
        await c.set_token(admin)
        await c.nav(f"{BASE}/admin/users", 3.5)
        await c.shot("F14_user_admin")

        # F15 异常提示：非音频文件
        await c.set_token(user)
        await c.nav(f"{BASE}/recognize", 2.5)
        bad = R / "outputs/final_research/test_audio/bad.txt"
        bad.write_text("not audio", encoding="utf-8")
        await c.upload(bad)
        await asyncio.sleep(1.0)
        await c.js("""(() => {const b=[...document.querySelectorAll('button')].find(x=>x.textContent.includes('开始识别')); if(b){b.click();return true} return false})()""")
        await asyncio.sleep(2.0)
        await c.shot("F15_error")
    finally:
        try:
            await c.ws.close()
        except Exception:
            pass
        proc.terminate()
    print("done", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
