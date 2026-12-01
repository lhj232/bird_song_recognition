/**
 * 生成 src/assets/birdImages.json:{ primary_label: iNaturalist 图片外链 }
 *
 * 用法(在 frontend/ 目录下,Node 18+):
 *   node scripts/gen-bird-images.mjs --csv "D:/data/train_metadata.csv"
 *
 * 可选参数:
 *   --out         输出路径,默认 src/assets/birdImages.json
 *   --delay       请求间隔毫秒,默认 1100(iNaturalist 建议不超过约 1 次/秒)
 *   --refresh     忽略缓存重新查询
 *   --fallback    单张兜底图片url路径（优先级最高）
 *   --fallback-dir 兜底图片目录，读取 scripts/out/birdImages.missing.txt 顺序，依次分配 1.jpg,2.jpg…
 *
 * 行为:
 *   - 只做学名精确匹配(取前两个词,忽略大小写),不模糊猜测;匹配不上就不写入
 *   - 只引用外链,不下载图片
 *   - 中断后重跑会读取缓存 scripts/.cache/inat.json,只查还没查过的
 *   - 署名/许可证写到 scripts/out/birdImages.credits.json;未命中写到 scripts/out/birdImages.missing.txt
 *   - --fallback-dir: 读取 missing.txt 的行顺序，对缺失条目依次分配 /1.jpg /2.jpg …
 */
import fs from 'node:fs'
import path from 'node:path'
import { parseArgs, readCsvFile, speciesBinomial } from './lib/csv.mjs'

const args = parseArgs(process.argv.slice(2))
if (!args.csv || args.csv === true) {
  console.error('缺少 --csv,例如:node scripts/gen-bird-images.mjs --csv "D:/data/train_metadata.csv"')
  process.exit(1)
}

const OUT = typeof args.out === 'string' ? args.out : 'src/assets/birdImages.json'
const DELAY = Number(args.delay) > 0 ? Number(args.delay) : 1100
const CACHE_FILE = 'scripts/.cache/inat.json'
const REPORT_DIR = 'scripts/out'
const MISSING_TXT_PATH = path.join(REPORT_DIR, 'birdImages.missing.txt')
const API = 'https://api.inaturalist.org/v1/taxa'

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const FALLBACK = typeof args.fallback === 'string' ? args.fallback : ''
const FALLBACK_DIR = typeof args['fallback-dir'] === 'string' ? args['fallback-dir'] : ''

function ensureDir(file) {
  fs.mkdirSync(path.dirname(file), { recursive: true })
}

/**
 * 读取 missing.txt，返回 label 数组，保持文件内顺序
 * @returns {string[]} label列表
 */
function readMissingLabels() {
  if (!fs.existsSync(MISSING_TXT_PATH)) return []
  const content = fs.readFileSync(MISSING_TXT_PATH, 'utf-8')
  const lines = content.split('\n').filter(l => l.trim())
  // 每行格式 label\t学名\t状态，取第一列
  return lines.map(line => line.split('\t')[0].trim())
}

// ---------- 读取 label -> 学名 ----------
const { headers, rows } = readCsvFile(args.csv)
if (!headers.includes('primary_label')) {
  console.error(`CSV 缺少 primary_label 列,现有列:${headers.join(', ')}`)
  process.exit(1)
}
const SCI_COLS = ['scientific_name', 'sci_name', 'latin_name']
const sciCol = SCI_COLS.find((c) => headers.includes(c))
if (!sciCol) {
  console.error(`CSV 里找不到学名列(尝试过 ${SCI_COLS.join('/')}),现有列:${headers.join(', ')}`)
  process.exit(1)
}

const labelToSci = new Map()
for (const r of rows) {
  const label = r.primary_label
  const sci = r[sciCol]
  if (label && sci && !labelToSci.has(label)) labelToSci.set(label, sci)
}
console.log(`读取到 ${labelToSci.size} 个鸟种(学名列:${sciCol})`)

// ---------- 缓存 ----------
let cache = {}
if (!args.refresh && fs.existsSync(CACHE_FILE)) {
  try {
    cache = JSON.parse(fs.readFileSync(CACHE_FILE, 'utf-8'))
    console.log(`载入缓存 ${Object.keys(cache).length} 条`)
  } catch {
    console.warn('缓存文件损坏,已忽略')
  }
}
function saveCache() {
  ensureDir(CACHE_FILE)
  fs.writeFileSync(CACHE_FILE, JSON.stringify(cache, null, 2), 'utf-8')
}

// ---------- 查询 ----------
async function fetchTaxon(sciName, attempt = 1) {
  const url = new URL(API)
  url.searchParams.set('q', sciName)
  url.searchParams.set('rank', 'species')
  url.searchParams.set('is_active', 'true')
  url.searchParams.set('per_page', '10')

  let resp
  try {
    resp = await fetch(url, {
      headers: { 'User-Agent': 'MambaBird-course-project/1.0', Accept: 'application/json' },
    })
  } catch (e) {
    if (attempt < 3) {
      await sleep(3000 * attempt)
      return fetchTaxon(sciName, attempt + 1)
    }
    throw e
  }

  if (resp.status === 429 || resp.status >= 500) {
    if (attempt >= 4) throw new Error(`HTTP ${resp.status}`)
    const wait = 30_000 * attempt
    console.warn(`  HTTP ${resp.status},${wait / 1000}s 后重试…`)
    await sleep(wait)
    return fetchTaxon(sciName, attempt + 1)
  }
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`)

  const data = await resp.json()
  const want = speciesBinomial(sciName)
  const hit = (data.results ?? []).find(
    (t) => speciesBinomial(t.name) === want && t.default_photo,
  )
  if (!hit) return { miss: true }

  const p = hit.default_photo
  const imageUrl = p.medium_url || p.url
  if (!imageUrl) return { miss: true }
  return {
    url: imageUrl,
    taxon_id: hit.id,
    matched_name: hit.name,
    attribution: p.attribution ?? null,
    license_code: p.license_code ?? null,
  }
}

const labels = [...labelToSci.keys()]
const todo = labels.filter((l) => !(l in cache))
console.log(`待查询 ${todo.length} 个(其余使用缓存)`)

const failed = []
let done = 0
for (const label of todo) {
  const sci = labelToSci.get(label)
  try {
    cache[label] = await fetchTaxon(sci)
    const tag = cache[label].miss ? '未命中' : '命中'
    console.log(`[${++done}/${todo.length}] ${label}  ${sci}  → ${tag}`)
  } catch (e) {
    // 网络类失败不写缓存,下次重跑会再试
    failed.push(label)
    console.warn(`[${++done}/${todo.length}] ${label}  ${sci}  → 失败:${e.message}`)
  }
  if (done % 10 === 0) saveCache()
  await sleep(DELAY)
}
saveCache()

// ---------- 输出 ----------
const images = {}
const credits = {}
const missing = []
for (const label of labels.sort()) {
  const c = cache[label]
  if (c && !c.miss) {
    images[label] = c.url
    credits[label] = {
      scientific_name: labelToSci.get(label),
      taxon_id: c.taxon_id,
      attribution: c.attribution,
      license_code: c.license_code ?? null,
    }
  } else {
    missing.push(`${label}\t${labelToSci.get(label)}\t${c ? '未命中' : '查询失败'}`)
  }
}

ensureDir(OUT)
fs.writeFileSync(OUT, JSON.stringify(images, null, 2) + '\n', 'utf-8')
fs.mkdirSync(REPORT_DIR, { recursive: true })
fs.writeFileSync(
  path.join(REPORT_DIR, 'birdImages.credits.json'),
  JSON.stringify(credits, null, 2) + '\n',
  'utf-8',
)
fs.writeFileSync(MISSING_TXT_PATH, missing.join('\n') + '\n', 'utf-8')

// ========== fallback-dir 处理逻辑（在写完 missing.txt 之后执行） ==========
if (FALLBACK_DIR) {
  // 校验目录存在
  if (!fs.existsSync(FALLBACK_DIR)) {
    console.warn(`--fallback-dir 目录不存在：${FALLBACK_DIR}，跳过兜底图片分配`)
  } else {
    const missLabels = readMissingLabels()
    console.log(`\nfallback-dir: 将为 ${missLabels.length} 个缺失鸟种分配本地兜底图`)
    missLabels.forEach((label, idx) => {
      // public目录下资源，前端路径直接 /1.jpg，不要绝对磁盘路径
      const publicImgPath = `/${idx + 1}.jpg`
      // 优先级：--fallback > fallback-dir
      if (FALLBACK) {
        images[label] = FALLBACK
      } else {
        images[label] = publicImgPath
      }
    })
    // 重新写入 birdImages.json，补全兜底图
    fs.writeFileSync(OUT, JSON.stringify(images, null, 2) + '\n', 'utf-8')
    console.log(`已更新 ${OUT}，补充兜底图片，最大序号：${missLabels.length}.jpg`)
  }
} else if (FALLBACK) {
  // 原有单 fallback 逻辑
  const missLabels = readMissingLabels()
  missLabels.forEach(label => {
    images[label] = FALLBACK
  })
  fs.writeFileSync(OUT, JSON.stringify(images, null, 2) + '\n', 'utf-8')
}

console.log('\n完成')
console.log(`  写入 ${Object.keys(images).length} 条 → ${OUT}`)
console.log(`  未命中/失败 ${missing.length} 条 → ${REPORT_DIR}/birdImages.missing.txt`)
if (failed.length) console.log(`  其中网络失败 ${failed.length} 条,重跑本脚本即可续查`)