<template>
  <div class="species">
    <div class="page-head">
      <div>
        <h2>鸟类科普</h2>
        <p>
          共 {{ total }} 个鸟种 · 点击卡片查看形态、鸣声、习性与相关识别记录
        </p>
      </div>
      <el-input
        v-model="q"
        class="search"
        placeholder="搜索鸟名(中/英/学名)、代码、别名或目名"
        clearable
        size="large"
        :prefix-icon="Search"
        @keyup.enter="search"
        @clear="search"
      />
    </div>

    <div class="layout">
      <!-- ================= 分类树 ================= -->
      <aside class="mb-card tree-card">
        <h3 class="mb-card-title">{{ taxo?.has_family ? '分类(目 · 科)' : '分类(属)' }}</h3>
        <el-input
          v-model="treeFilterText"
          :placeholder="taxo?.has_family ? '过滤目/科(支持中文目名)' : '过滤分类名'"
          size="small"
          clearable
          :prefix-icon="Search"
          class="tree-filter"
        />
        <div v-loading="taxoLoading" class="tree-wrap">
          <el-tree
            ref="treeRef"
            :data="treeData"
            node-key="key"
            :props="{ label: 'label', children: 'children' }"
            :expand-on-click-node="false"
            :filter-node-method="filterNode"
            :default-expanded-keys="['all']"
            :current-node-key="currentKey"
            highlight-current
            @node-click="onNode"
          >
            <template #default="{ data }">
              <div class="tnode" :class="{ dim: data.kind === 'none' }">
                <span class="tlabel" :title="data.labelCn ? `${data.label} ${data.labelCn}` : data.label">
                  <span class="tlatin">{{ data.label }}</span>
                  <span v-if="data.labelCn" class="tcn">{{ data.labelCn }}</span>
                </span>
                <span class="tcount">{{ data.count }}</span>
              </div>
            </template>
          </el-tree>
        </div>
        <p v-if="taxo && !taxo.has_family" class="tree-hint">
          尚未导入科/目分类表,已按属分组。导入方式见 README(init_data.py --taxonomy)。
        </p>
      </aside>

      <!-- ================= 卡片列表 ================= -->
      <section class="list-col">
        <div v-if="activeFilterText" class="chips">
          <el-tag closable effect="light" round @close="clearFilter">
            {{ activeFilterText }}
          </el-tag>
        </div>
        <p v-if="!hasNames" class="hint">
          未加载中文名映射(birdNames.json 为空),卡片显示英文名;搜索只支持英文名、学名、代码与别名。
        </p>

        <div v-loading="loading" class="cards" :class="{ empty: !items.length && !loading }">
          <div
            v-for="s in items"
            :key="s.primary_label"
            class="mb-card hoverable bird-card"
            @click="goDetail(s.primary_label)"
          >
            <div class="cover">
              <img
                v-if="imgOf(s.primary_label) && !failed.has(s.primary_label)"
                :src="imgOf(s.primary_label)!"
                :alt="s.primary_label"
                loading="lazy"
                referrerpolicy="no-referrer"
                @error="failed.add(s.primary_label)"
              />
              <div v-else class="img-placeholder">
                <el-icon :size="34"><Picture /></el-icon>
              </div>
              <el-tag
                v-if="conservationMeta(s.conservation_status)"
                class="cons"
                size="small"
                effect="dark"
                round
                :color="conservationMeta(s.conservation_status)!.color"
                style="border: 0"
              >
                {{ conservationMeta(s.conservation_status)!.label }}
              </el-tag>
            </div>
            <div class="info">
              <div class="zh-name title">
                {{ displayName(s.primary_label, s.english_name, s.scientific_name) }}
              </div>
              <div class="latin sci">{{ s.scientific_name ?? '—' }}</div>
              <div class="foot">
                <span class="mono muted">{{ s.primary_label }}</span>
                <span v-if="s.family || s.genus" class="muted fam">
                  {{ s.family ?? s.genus }}
                </span>
              </div>
            </div>
          </div>

          <el-empty v-if="!items.length && !loading" description="没有符合条件的鸟种" />
        </div>

        <div class="pager">
          <el-pagination
            v-model:current-page="page"
            v-model:page-size="pageSize"
            :total="total"
            :page-sizes="[24, 48, 96]"
            layout="total, sizes, prev, pager, next"
            background
            @current-change="load"
            @size-change="onSizeChange"
          />
        </div>
      </section>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { ElTree } from 'element-plus'
import { Search } from '@element-plus/icons-vue'
import { api, type SpeciesItem, type SpeciesListQuery, type TaxonomyResponse } from '@/api'
import { birdImage, displayName, hasBirdNames, labelsByZh } from '@/utils/birds'
import { conservationMeta } from '@/utils/format'

const router = useRouter()
const hasNames = hasBirdNames()

/* ------------------------------ 列表 ------------------------------ */
const loading = ref(false)
const items = ref<SpeciesItem[]>([])
const total = ref(0)
const page = ref(1)
const pageSize = ref(24)
const q = ref('')

const failed = reactive(new Set<string>())
const imgOf = (label: string) => birdImage(label)

/** 当前分类筛选(三选一,空串表示不筛);orderCn 仅用于显示筛选标签 */
const sel = reactive({ order: '', orderCn: '', family: '', genus: '' })

function buildQuery(): SpeciesListQuery {
  const query: SpeciesListQuery = {
    page: page.value,
    page_size: pageSize.value,
    order_name: sel.order,
    family: sel.family,
    genus: sel.genus,
  }
  const kw = q.value.trim()
  if (kw) {
    // 中文关键词先反查 label(后端没有中文鸟名),没命中再按普通关键词搜
    // (后端 q 同时匹配拉丁目名与中文目名)
    const ls = labelsByZh(kw)
    if (ls.length) query.labels = ls.join(',')
    else query.q = kw
  }
  return query
}

let reqId = 0
async function load() {
  const id = ++reqId
  loading.value = true
  try {
    const resp = await api.listSpecies(buildQuery())
    if (id !== reqId) return
    items.value = resp.items
    total.value = resp.total
  } catch {
    /* 拦截器已提示 */
  } finally {
    if (id === reqId) loading.value = false
  }
}

function search() {
  page.value = 1
  load()
}
function onSizeChange() {
  page.value = 1
  load()
}

function goDetail(label: string) {
  router.push(`/species/${encodeURIComponent(label)}`)
}

/* ------------------------------ 分类树 ------------------------------ */
interface TNode {
  key: string
  /** 拉丁名(目/科/属名) */
  label: string
  /** 中文目名,仅目节点可能有 */
  labelCn?: string
  count: number
  kind: 'all' | 'order' | 'family' | 'genus' | 'none'
  value?: string
  children?: TNode[]
}

/** 后端 taxonomy 的目节点带 order_cn;这里补在类型上,不依赖 api/index.ts 是否已更新 */
type OrderNode = TaxonomyResponse['orders'][number] & { order_cn?: string | null }

const taxo = ref<TaxonomyResponse | null>(null)
const taxoLoading = ref(false)
const treeRef = ref<InstanceType<typeof ElTree>>()
const treeFilterText = ref('')
const currentKey = ref('all')

const treeData = computed<TNode[]>(() => {
  const t = taxo.value
  if (!t) return []

  let children: TNode[]
  if (t.has_family) {
    children = (t.orders as OrderNode[]).map((o) => ({
      key: `o:${o.name ?? ''}`,
      label: o.name ?? '未归类目',
      labelCn: o.order_cn || undefined,
      count: o.count,
      kind: o.name ? 'order' : 'none',
      value: o.name ?? undefined,
      children: o.families.map((f) => ({
        key: `f:${o.name ?? ''}|${f.name ?? ''}`,
        label: f.name ?? '未归类科',
        count: f.count,
        kind: f.name ? 'family' : 'none',
        value: f.name ?? undefined,
      })),
    }))
  } else {
    children = t.genera.map((g) => ({
      key: `g:${g.name ?? ''}`,
      label: g.name ?? '未归类属',
      count: g.count,
      kind: g.name ? 'genus' : 'none',
      value: g.name ?? undefined,
    }))
  }

  const all = children.reduce((s, c) => s + c.count, 0)
  return [{ key: 'all', label: '全部鸟种', count: all, kind: 'all', children }]
})

/** 同时匹配拉丁名与中文目名 */
function filterNode(value: string, data: any): boolean {
  if (!value) return true
  const kw = value.trim().toLowerCase()
  return (
    String(data.label).toLowerCase().includes(kw) ||
    String(data.labelCn ?? '').toLowerCase().includes(kw)
  )
}
watch(treeFilterText, (v) => treeRef.value?.filter(v))

function onNode(n: TNode) {
  if (n.kind === 'none') return // 未归类节点后端无法筛选
  sel.order = sel.orderCn = sel.family = sel.genus = ''
  if (n.kind === 'order') {
    sel.order = n.value!
    sel.orderCn = n.labelCn ?? ''
  } else if (n.kind === 'family') sel.family = n.value!
  else if (n.kind === 'genus') sel.genus = n.value!
  currentKey.value = n.key
  search()
}

const activeFilterText = computed(() => {
  if (sel.order) return `目:${sel.order}${sel.orderCn ? ' ' + sel.orderCn : ''}`
  if (sel.family) return `科:${sel.family}`
  if (sel.genus) return `属:${sel.genus}`
  return ''
})

function clearFilter() {
  sel.order = sel.orderCn = sel.family = sel.genus = ''
  currentKey.value = 'all'
  treeRef.value?.setCurrentKey('all')
  search()
}

async function loadTaxonomy() {
  taxoLoading.value = true
  try {
    taxo.value = await api.speciesTaxonomy()
  } catch {
    /* 拦截器已提示 */
  } finally {
    taxoLoading.value = false
  }
}

onMounted(() => {
  loadTaxonomy()
  load()
})
</script>

<style scoped>
.search {
  width: 340px;
}
.layout {
  display: grid;
  grid-template-columns: 290px minmax(0, 1fr);
  gap: 18px;
  align-items: start;
}

/* ---------- 分类树 ---------- */
.tree-card {
  position: sticky;
  top: 0;
  padding: 18px 14px 14px;
}
.tree-card .mb-card-title {
  padding: 0 6px;
}
.tree-filter {
  margin: 0 6px 10px;
  width: calc(100% - 12px);
}
.tree-wrap {
  max-height: calc(100vh - 300px);
  min-height: 80px;
  overflow-y: auto;
}
.tnode {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding-right: 6px;
  font-size: 13px;
}
.tnode.dim {
  color: var(--mb-text-3);
  cursor: not-allowed;
}
.tlabel {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.tcn {
  margin-left: 6px;
  font-size: 12px;
  font-weight: 600;
  color: var(--mb-green-700);
}
.tcount {
  flex: none;
  padding: 0 7px;
  border-radius: 10px;
  font-size: 11px;
  line-height: 18px;
  color: var(--mb-green-700);
  background: var(--mb-green-50);
}
.tree-hint {
  margin: 10px 6px 0;
  font-size: 12px;
  line-height: 1.6;
  color: var(--mb-text-3);
}
:deep(.el-tree) {
  background: transparent;
  --el-tree-node-hover-bg-color: var(--mb-green-50);
}
:deep(.el-tree--highlight-current .el-tree-node.is-current > .el-tree-node__content) {
  background: var(--mb-green-100);
  font-weight: 600;
}

/* ---------- 列表 ---------- */
.chips {
  margin-bottom: 12px;
}
.hint {
  margin: 0 0 12px;
  font-size: 12px;
  color: var(--mb-text-3);
}
.cards {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
  gap: 16px;
  min-height: 160px;
}
.cards.empty {
  display: block;
}
.bird-card {
  padding: 0;
  overflow: hidden;
}
.cover {
  position: relative;
  height: 150px;
  background: var(--mb-green-50);
}
.cover img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.cons {
  position: absolute;
  top: 10px;
  right: 10px;
}
.info {
  padding: 12px 14px 14px;
}
.title {
  font-size: 16px;
  line-height: 1.3;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.sci {
  margin-top: 2px;
  font-size: 12px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.foot {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  margin-top: 10px;
  font-size: 12px;
}
.fam {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.pager {
  display: flex;
  justify-content: flex-end;
  margin-top: 20px;
}

@media (max-width: 1000px) {
  .layout {
    grid-template-columns: 1fr;
  }
  .tree-card {
    position: static;
  }
  .tree-wrap {
    max-height: 260px;
  }
  .search {
    width: 100%;
  }
  .page-head {
    flex-direction: column;
    align-items: stretch;
  }
}
</style>