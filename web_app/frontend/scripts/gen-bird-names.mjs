/**
 * 生成 src/assets/birdNames.json:{ primary_label: 中文名 }
 *
 * 数据来源由你提供:一份"学名 → 中文名"的 CSV(见下方说明),脚本不内置、不编造任何中文名。
 *
 * 用法(在 frontend/ 目录下,Node 18+):
 *   node scripts/gen-bird-names.mjs \
 *     --csv   "D:/data/train_metadata.csv" \
 *     --names "D:/data/bird_names_zh.csv"
 *
 * 可选参数:
 *   --sci-col  名录表里学名的列名,默认 scientific_name
 *   --zh-col   名录表里中文名的列名,默认 zh_name
 *   --out      输出路径,默认 src/assets/birdNames.json
 *
 * 名录表(--names)要求:UTF-8 的 CSV,首行表头,至少有"学名"和"中文名"两列。
 *   例如从 IOC World Bird List 多语言对照表(含简体中文列)或你手里的中国鸟类名录
 *   导出为 CSV,再把列名改成 scientific_name / zh_name,或用 --sci-col / --zh-col 指定。
 *
 * 行为:
 *   - 只做学名精确匹配(取前两个词,忽略大小写);对不上的不写入,列入 missing 报告
 *   - 已存在的 birdNames.json 条目优先保留(你手工补的不会被覆盖)
 *   - 报告:scripts/out/birdNames.missing.txt(对不上的)、birdNames.conflicts.txt(名录里同一学名多个中文名)
 */
import fs from 'node:fs'
import path from 'node:path'
import { parseArgs, readCsvFile, speciesBinomial } from './lib/csv.mjs'

const args = parseArgs(process.argv.slice(2))
if (!args.csv || args.csv === true || !args.names || args.names === true) {
  console.error(
    '缺少参数。示例:\n  node scripts/gen-bird-names.mjs --csv "D:/data/train_metadata.csv" --names "D:/data/bird_names_zh.csv"',
  )
  process.exit(1)
}

const OUT = typeof args.out === 'string' ? args.out : 'src/assets/birdNames.json'
const SCI_COL = typeof args['sci-col'] === 'string' ? args['sci-col'] : 'scientific_name'
const ZH_COL = typeof args['zh-col'] === 'string' ? args['zh-col'] : 'zh_name'
const REPORT_DIR = 'scripts/out'

// ---------- 数据集:label -> 学名 ----------
const meta = readCsvFile(args.csv)
if (!meta.headers.includes('primary_label')) {
  console.error(`${args.csv} 缺少 primary_label 列,现有列:${meta.headers.join(', ')}`)
  process.exit(1)
}
const META_SCI_COLS = ['scientific_name', 'sci_name', 'latin_name']
const metaSciCol = META_SCI_COLS.find((c) => meta.headers.includes(c))
if (!metaSciCol) {
  console.error(`${args.csv} 里找不到学名列,现有列:${meta.headers.join(', ')}`)
  process.exit(1)
}
const labelToSci = new Map()
for (const r of meta.rows) {
  if (r.primary_label && r[metaSciCol] && !labelToSci.has(r.primary_label)) {
    labelToSci.set(r.primary_label, r[metaSciCol])
  }
}
console.log(`数据集鸟种 ${labelToSci.size} 个`)

// ---------- 名录表:学名 -> 中文名 ----------
const names = readCsvFile(args.names)
if (!names.headers.includes(SCI_COL) || !names.headers.includes(ZH_COL)) {
  console.error(
    `名录表缺少列。需要 ${SCI_COL} 和 ${ZH_COL},现有列:${names.headers.join(', ')}\n` +
      '可用 --sci-col / --zh-col 指定实际列名。',
  )
  process.exit(1)
}

const sciToZh = new Map()
const conflicts = []
for (const r of names.rows) {
  const key = speciesBinomial(r[SCI_COL])
  const zh = (r[ZH_COL] ?? '').trim()
  if (!key || !zh) continue
  if (sciToZh.has(key) && sciToZh.get(key) !== zh) {
    conflicts.push(`${key}\t保留:${sciToZh.get(key)}\t忽略:${zh}`)
    continue
  }
  if (!sciToZh.has(key)) sciToZh.set(key, zh)
}
console.log(`名录表有效条目 ${sciToZh.size} 条`)

// ---------- 合并(保留已有手工条目)----------
let existing = {}
if (fs.existsSync(OUT)) {
  try {
    existing = JSON.parse(fs.readFileSync(OUT, 'utf-8'))
  } catch {
    console.warn(`${OUT} 不是有效 JSON,已忽略`)
  }
}

const result = {}
const missing = []
let kept = 0
let added = 0
for (const label of [...labelToSci.keys()].sort()) {
  if (typeof existing[label] === 'string' && existing[label].trim()) {
    result[label] = existing[label].trim()
    kept++
    continue
  }
  const zh = sciToZh.get(speciesBinomial(labelToSci.get(label)))
  if (zh) {
    result[label] = zh
    added++
  } else {
    missing.push(`${label}\t${labelToSci.get(label)}`)
  }
}

fs.mkdirSync(path.dirname(OUT), { recursive: true })
fs.writeFileSync(OUT, JSON.stringify(result, null, 2) + '\n', 'utf-8')
fs.mkdirSync(REPORT_DIR, { recursive: true })
fs.writeFileSync(path.join(REPORT_DIR, 'birdNames.missing.txt'), missing.join('\n') + '\n', 'utf-8')
fs.writeFileSync(path.join(REPORT_DIR, 'birdNames.conflicts.txt'), conflicts.join('\n') + '\n', 'utf-8')

console.log('\n完成')
console.log(`  写入 ${Object.keys(result).length} 条 → ${OUT}(保留手工 ${kept},新匹配 ${added})`)
console.log(`  未匹配 ${missing.length} 条 → ${REPORT_DIR}/birdNames.missing.txt`)
if (conflicts.length) console.log(`  名录同名冲突 ${conflicts.length} 条 → ${REPORT_DIR}/birdNames.conflicts.txt`)
if (missing.length) console.log('  未匹配的多半是学名改名/异名,请对照报告手工补进 birdNames.json 再重跑(手工条目会保留)')