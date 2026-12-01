/**
 * 极简 CSV 解析(无依赖):支持 BOM、引号包裹、引号内逗号/换行、"" 转义、CRLF。
 * 返回 { headers: string[], rows: Record<string,string>[] }
 */
import fs from 'node:fs'

export function parseCsv(text) {
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1)

  const records = []
  let field = ''
  let record = []
  let inQuotes = false

  const endField = () => {
    record.push(field)
    field = ''
  }
  const endRecord = () => {
    endField()
    // 跳过完全空行
    if (!(record.length === 1 && record[0] === '')) records.push(record)
    record = []
  }

  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (inQuotes) {
      if (c === '"') {
        if (text[i + 1] === '"') {
          field += '"'
          i++
        } else {
          inQuotes = false
        }
      } else {
        field += c
      }
    } else if (c === '"') {
      inQuotes = true
    } else if (c === ',') {
      endField()
    } else if (c === '\n') {
      endRecord()
    } else if (c === '\r') {
      // 忽略,由 \n 结束记录
    } else {
      field += c
    }
  }
  if (field !== '' || record.length > 0) endRecord()

  if (records.length === 0) return { headers: [], rows: [] }
  const headers = records[0].map((h) => h.trim())
  const rows = records.slice(1).map((r) => {
    const o = {}
    headers.forEach((h, idx) => {
      o[h] = (r[idx] ?? '').trim()
    })
    return o
  })
  return { headers, rows }
}

export function readCsvFile(path) {
  if (!fs.existsSync(path)) {
    throw new Error(`文件不存在:${path}`)
  }
  return parseCsv(fs.readFileSync(path, 'utf-8'))
}

/** 解析 --key value / --flag 形式的命令行参数 */
export function parseArgs(argv) {
  const out = {}
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (!a.startsWith('--')) continue
    const key = a.slice(2)
    const next = argv[i + 1]
    if (next === undefined || next.startsWith('--')) {
      out[key] = true
    } else {
      out[key] = next
      i++
    }
  }
  return out
}

/** 取学名前两个词(属 + 种加词),统一小写;三名法(亚种)降到种 */
export function speciesBinomial(name) {
  if (!name) return ''
  const parts = name.trim().replace(/\s+/g, ' ').split(' ')
  return parts.slice(0, 2).join(' ').toLowerCase()
}