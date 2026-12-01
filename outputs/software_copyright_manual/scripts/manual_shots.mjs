// 真实界面操作与截图：node manual_shots.mjs <baseUrl> <outDir> <audioPath>
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import http from 'node:http'
import path from 'node:path'

const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
const [, , BASE, OUT, AUDIO] = process.argv
const port = 9231
const profile = 'C:\\Users\\Administrator\\Documents\\deepseek-harness\\default-workspace\\cdp-manual'
const W = 1600
const H = 2400

const chrome = spawn(CHROME, [
  '--headless=new', '--disable-gpu', '--hide-scrollbars', '--no-first-run',
  '--disable-extensions', '--no-default-browser-check',
  `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  `--window-size=${W},${H}`, 'about:blank',
], { stdio: 'ignore' })

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

function req(p, method = 'GET', body) {
  return new Promise((resolve, reject) => {
    const r = http.request({ host: '127.0.0.1', port, path: p, method, headers: body ? { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) } : {} }, (res) => {
      let d = ''
      res.on('data', (c) => (d += c))
      res.on('end', () => resolve(d))
    })
    r.on('error', reject)
    if (body) r.write(body)
    r.end()
  })
}

async function main() {
  for (let i = 0; i < 80; i++) { try { await req('/json/version'); break } catch { await sleep(400) } }

  // 1) 真实登录（走 /api/auth/login）
  const loginResp = await fetch('http://127.0.0.1:8000/api/auth/login', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username: 'admin', password: 'admin123456' }),
  })
  if (!loginResp.ok) throw new Error('登录失败 HTTP ' + loginResp.status)
  const login = await loginResp.json()
  const token = login.access_token
  console.log('login ok, role=' + (login.user?.role))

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

  const js = async (expr) => {
    const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true })
    return r.result?.result?.value
  }
  const waitFor = async (expr, ms = 90000) => {
    const t0 = Date.now()
    while (Date.now() - t0 < ms) { if (await js(expr)) return true; await sleep(400) }
    return false
  }
  const shot = async (name, full = true) => {
    const r = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: full })
    const f = path.join(OUT, name + '.png')
    fs.writeFileSync(f, Buffer.from(r.result.data, 'base64'))
    console.log('shot', name, fs.statSync(f).size)
  }
  const go = async (hash, waitExpr) => {
    await js(`location.href='${BASE}${hash}'`)
    await sleep(1200)
    await waitFor(waitExpr)
    await sleep(600)
  }

  await send('Page.enable')
  await send('DOM.enable')
  await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false })

  // ---------- 01 登录页 ----------
  await js(`localStorage.clear()`)
  await go('/login', `!!document.querySelector('input')`)
  await shot('01_login')

  // 注入令牌（真实登录获得）后进入系统
  await js(`localStorage.setItem('mb_token', ${JSON.stringify(token)})`)

  // ---------- 02 首页 ----------
  await go('/overview', `document.body.innerText.includes('数据概览')`)
  await shot('02_home')

  // ---------- 03 导航（鸟类科普页，侧栏完整可见） ----------
  await go('/species', `document.body.innerText.includes('鸟类科普')`)
  await shot('03_navigation')

  // ---------- 04 上传页 ----------
  await go('/recognize', `document.body.innerText.includes('声音识别')`)
  await shot('04_audio_upload')

  // 真实选择文件
  const doc = await send('DOM.getDocument', { depth: -1 })
  const q = await send('DOM.querySelector', { nodeId: doc.result.root.nodeId, selector: 'input[type=file]' })
  if (!q.result?.nodeId) throw new Error('未找到上传控件')
  await send('DOM.setFileInputFiles', { files: [AUDIO], nodeId: q.result.nodeId })
  await waitFor(`document.body.innerText.includes('XC721325') || document.body.innerText.includes('comsan')`, 20000)
  await sleep(800)
  await shot('04b_file_selected')

  // ---------- 05 单模型识别 ----------
  await js(`(()=>{const b=[...document.querySelectorAll('button')].find(x=>x.innerText.includes('开始识别'));if(b){b.click();return true}return false})()`)
  const ok05 = await waitFor(`document.body.innerText.includes('Top-5 候选鸟种')`, 180000)
  console.log('recognize done:', ok05)
  await sleep(1500)
  await shot('05_recognition')

  // ---------- 06 模型选择 / 多模型对比开关 ----------
  await js(`(()=>{const s=document.querySelector('.el-switch');if(s){s.click();return true}return false})()`)
  await sleep(1500)
  await shot('06_model_selection')

  // ---------- 07 多模型对比结果 ----------
  await js(`(()=>{const b=[...document.querySelectorAll('button')].find(x=>x.innerText.includes('开始对比识别'));if(b){b.click();return true}return false})()`)
  const ok07 = await waitFor(`document.body.innerText.includes('多模型对比') && document.body.innerText.includes('Top-5 候选鸟种')`, 240000)
  console.log('compare done:', ok07)
  await sleep(2500)
  await shot('07_multi_model_compare')

  // ---------- 08 Top-K 结果区（定位到结果面板） ----------
  await js(`(()=>{const e=[...document.querySelectorAll('h3')].find(x=>x.innerText.includes('Top-5'));if(e){e.scrollIntoView({block:'start'});return true}return false})()`)
  await sleep(800)
  await shot('08_topk_result', false)

  // ---------- 09 音频分析 ----------
  await js(`(()=>{const b=[...document.querySelectorAll('button')].find(x=>x.innerText.includes('特征分析'));if(b){b.click();return true}return false})()`)
  const ok09 = await waitFor(`document.body.innerText.includes('识别时间轴') && document.querySelectorAll('canvas').length >= 2`, 240000)
  console.log('analysis done:', ok09)
  await sleep(3000)
  await js(`(()=>{const e=[...document.querySelectorAll('h3,h4')].find(x=>x.innerText.includes('识别时间轴'));if(e){e.scrollIntoView({block:'start'});return true}return false})()`)
  await sleep(800)
  await shot('09_audio_analysis')

  // ---------- 10 历史记录 ----------
  await go('/history', `document.body.innerText.includes('识别记录')`)
  await sleep(1500)
  await shot('10_history')

  // ---------- 11 系统信息（若存在系统信息卡片则截取） ----------
  const hasSys = await js(`document.body.innerText.includes('系统信息')`)
  console.log('system info section present:', hasSys)

  console.log('DONE')
  ws.close(); chrome.kill()
}

main().catch((e) => { console.error('FAIL', e.message); chrome.kill(); process.exit(1) })
