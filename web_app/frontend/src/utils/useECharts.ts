import { onBeforeUnmount, type Ref } from 'vue'
import * as echarts from 'echarts'
import type { EChartsOption } from 'echarts'

/**
 * ECharts 组合式封装:
 * - 容器元素存在时才初始化(支持 v-if 后下一个 tick 再 setOption)
 * - ResizeObserver 自适应
 * - 组件卸载自动销毁
 */
export function useECharts(el: Ref<HTMLElement | undefined | null>) {
  let chart: echarts.ECharts | null = null
  let ro: ResizeObserver | null = null
  let clickHandler: ((params: any) => void) | null = null

  function dispose() {
    ro?.disconnect()
    ro = null
    chart?.dispose()
    chart = null
  }

  function ensure(): echarts.ECharts | null {
    const dom = el.value
    if (!dom) return null
    // 容器被重建(v-if 切换)时,重新初始化
    if (chart && chart.getDom() !== dom) dispose()
    if (!chart) {
      chart = echarts.init(dom)
      ro = new ResizeObserver(() => chart?.resize())
      ro.observe(dom)
      if (clickHandler) chart.on('click', clickHandler)
    }
    return chart
  }

  function setOption(option: EChartsOption, notMerge = true) {
    ensure()?.setOption(option, notMerge)
  }

  function onClick(handler: (params: any) => void) {
    clickHandler = handler
    if (chart) {
      chart.off('click')
      chart.on('click', handler)
    }
  }

  function clear() {
    chart?.clear()
  }

  onBeforeUnmount(dispose)

  return { setOption, onClick, clear, dispose }
}