/**
 * 鸟名/图片查表。
 * - 中文名只来自 birdNames.json(label -> 中文名),查不到返回 null,绝不编造。
 * - 图片只来自 birdImages.json(label -> iNaturalist image_url),查不到返回 null,
 *   页面显示占位符。
 */
import birdNamesRaw from '@/assets/birdNames.json'
import birdImagesRaw from '@/assets/birdImages.json'

const birdNames = birdNamesRaw as Record<string, string>
const birdImages = birdImagesRaw as Record<string, string>

/** 中文名,查不到返回 null */
export function zhName(label?: string | null): string | null {
  if (!label) return null
  return birdNames[label] || null
}

/** 显示名:中文 > 英文名 > 学名 > 代码 */
export function displayName(
  label?: string | null,
  englishName?: string | null,
  scientificName?: string | null,
): string {
  return zhName(label) || englishName || scientificName || label || '—'
}

/** 副标题:有中文名时显示英文名,否则显示学名;避免和主标题重复 */
export function subName(
  label?: string | null,
  englishName?: string | null,
  scientificName?: string | null,
): string {
  if (zhName(label)) return englishName || scientificName || label || ''
  return englishName ? scientificName || '' : ''
}

/** iNaturalist 外链图片,查不到返回 null */
export function birdImage(label?: string | null): string | null {
  if (!label) return null
  return birdImages[label] || null
}

/** 把中文关键词反查成 label 列表(用于后端不支持中文搜索时) */
export function labelsByZh(keyword: string): string[] {
  const kw = keyword.trim()
  if (!kw) return []
  return Object.entries(birdNames)
    .filter(([, zh]) => zh.includes(kw))
    .map(([label]) => label)
}

export function hasBirdNames(): boolean {
  return Object.keys(birdNames).length > 0
}