// CDP 求值：node eval.mjs <url> <expr>
import { spawn } from 'node:child_process'
import http from 'node:http'

const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
const [, , url, expr] = process.argv
const port = 9224
const profile = 'C:\\Users\\Administrator\\Documents\\deepseek-harness\\default-workspace\\cdp-profile2'

const chrome = spawn(CHROME, [
  '--headless=new', '--disable-gpu', '--no-first-run',
  `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  '--window-size=1440,2200', 'about:blank',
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
  for (let i = 0; i < 80; i++) {
    try { await req('/json/version'); break } catch { await sleep(400) }
  }
  const target = JSON.parse(await req('/json/new?about:blank', 'PUT'))
  const ws = new WebSocket(target.webSocketDebuggerUrl)
  await new Promise((r) => ws.addEventListener('open', r))
  let id = 0
  const pending = new Map()
  ws.addEventListener('message', (ev) => {
    const m = JSON.parse(ev.data)
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id) }
  })
  const send = (method, params = {}) => new Promise((res) => {
    const mid = ++id; pending.set(mid, res); ws.send(JSON.stringify({ id: mid, method, params }))
  })
  await send('Page.enable')
  await send('Page.navigate', { url })
  let out = null
  for (let i = 0; i < 120; i++) {
    await sleep(500)
    const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true })
    const v = r.result?.result?.value
    if (v !== undefined && v !== null) { out = v; break }
  }
  console.log(typeof out === 'string' ? out : JSON.stringify(out))
  ws.close(); chrome.kill()
}

main().catch((e) => { console.error('FAIL', e.message); chrome.kill(); process.exit(1) })
