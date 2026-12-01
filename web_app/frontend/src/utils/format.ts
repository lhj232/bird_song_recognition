import type { ReviewStatus } from '@/api'

/** 复核状态展示 */
export const REVIEW_META: Record<
  ReviewStatus,
  { label: string; tag: 'info' | 'warning' | 'success' | 'danger'; color: string }
> = {
  pending: { label: '待复核', tag: 'info', color: '#8a9a91' },
  trusted: { label: '可信', tag: 'warning', color: '#d9a441' },
  untrusted: { label: '不可信', tag: 'danger', color: '#c4413f' },
  confirmed: { label: '已确认', tag: 'success', color: '#2f8062' },
}

export function reviewLabel(s?: string | null): string {
  return (s && REVIEW_META[s as ReviewStatus]?.label) || s || '—'
}

/** IUCN 红色名录等级(标准译名)。其他文本(如国家保护级别)原样显示 */
const IUCN: Record<string, { label: string; color: string }> = {
  LC: { label: '无危 LC', color: '#3a9a6e' },
  NT: { label: '近危 NT', color: '#8aa83a' },
  VU: { label: '易危 VU', color: '#d9a441' },
  EN: { label: '濒危 EN', color: '#d9783f' },
  CR: { label: '极危 CR', color: '#c4413f' },
  EW: { label: '野外灭绝 EW', color: '#7a3a6a' },
  EX: { label: '灭绝 EX', color: '#333333' },
  DD: { label: '数据缺乏 DD', color: '#8a9a91' },
  NE: { label: '未评估 NE', color: '#8a9a91' },
}

export function conservationMeta(code?: string | null): { label: string; color: string } | null {
  if (!code) return null
  const hit = IUCN[code.trim().toUpperCase()]
  return hit ?? { label: code, color: '#2f8062' }
}

/** 置信度 0~1 -> "93.4%";空值返回 — */
export function fmtPct(v?: number | null, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return `${(v * 100).toFixed(digits)}%`
}

export function fmtDuration(sec?: number | null): string {
  if (sec === null || sec === undefined) return '—'
  if (sec < 60) return `${sec.toFixed(1)} 秒`
  const m = Math.floor(sec / 60)
  return `${m} 分 ${(sec - m * 60).toFixed(0)} 秒`
}

export function fmtMs(ms?: number | null): string {
  if (ms === null || ms === undefined) return '—'
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} 秒` : `${ms.toFixed(0)} 毫秒`
}

export function fmtDateTime(iso?: string | null): string {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

export function fmtTimeMark(sec: number): string {
  const m = Math.floor(sec / 60)
  const s = sec - m * 60
  return `${String(m).padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`
}