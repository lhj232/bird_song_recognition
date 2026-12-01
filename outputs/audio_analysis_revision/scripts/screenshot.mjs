// CDP 全页截图：node screenshot.mjs <url> <out.png> [width] [height] [waitExpr]
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import http from 'node:http'

const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
const [, , url, out, W = '1440', H = '2400', waitExpr = 'window.__pvReady===true'] = process.argv
const port = 9223
const profile = 'C:\\Users\\Administrator\\Documents\\deepseek-harness\\default-workspace\\cdp-profile'

const chrome = spawn(CHROME, [
  '--headless=new', '--disable-gpu', '--hide-scrollbars', '--no-first-run',
  '--disable-extensions', '--no-default-browser-check',
  `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  `--window-size=${W},${H}`, 'about:blank',
], { stdio: 'ignore' })

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

function req(path, method = 'GET') {
  return new Promise((resolve, reject) => {
    const r = http.request({ host: '127.0.0.1', port, path, method }, (res) => {
      let d = ''
      res.on('data', (c) => (d += c))
      res.on('end', () => resolve(d))
    })
    r.on('error', reject)
    r.end()
  })
}

async function main() {
  let up = false
  for (let i = 0; i < 80; i++) {
    try { await req('/json/version'); up = true; break } catch { await sleep(400) }
  }
  if (!up) throw new Error('chrome devtools not reachable')

  const target = JSON.parse(await req('/json/new?about:blank', 'PUT'))
  const ws = new WebSocket(target.webSocketDebuggerUrl)
  await new Promise((r) => ws.addEventListener('open', r))

  let id = 0
  const pending = new Map()
  ws.addEventListener('message', (ev) => {
    const m = JSON.parse(ev.data)
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id) }
  })
  const send = (method, params = {}) =>
    new Promise((res) => {
      const mid = ++id
      pending.set(mid, res)
      ws.send(JSON.stringify({ id: mid, method, params }))
    })

  await send('Page.enable')
  await send('Emulation.setDeviceMetricsOverride', {
    width: Number(W), height: Number(H), deviceScaleFactor: 1, mobile: false,
  })
  await send('Page.navigate', { url })

  let ready = false
  for (let i = 0; i < 160; i++) {
    await sleep(500)
    const r = await send('Runtime.evaluate', { expression: waitExpr, returnByValue: true })
    if (r.result?.result?.value === true) { ready = true; break }
  }
  await sleep(2000)
  const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true })
  fs.writeFileSync(out, Buffer.from(shot.result.data, 'base64'))
  console.log(JSON.stringify({ ok: true, ready, out, bytes: fs.statSync(out).size }))
  ws.close()
  chrome.kill()
}

main().catch((e) => { console.error('FAIL', e.message); chrome.kill(); process.exit(1) })
