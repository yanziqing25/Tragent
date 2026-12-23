<script setup lang="ts">
import type { ECElementEvent, EChartsOption } from 'echarts'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { LineChart } from 'echarts/charts'
import {
  DataZoomInsideComponent,
  GridComponent,
  MarkAreaComponent,
  MarkLineComponent,
  MarkPointComponent,
  TooltipComponent,
} from 'echarts/components'
import { computed, ref, useTemplateRef, watch } from 'vue'
import VChart from 'vue-echarts'

import LineKey from '@/components/LineKey.vue'
import { Card } from '@/components/ui/card'
import { t } from '@/i18n'
import { holdTrade, type ChartTag } from '@/lib/reportChart'

use([
  CanvasRenderer,
  LineChart,
  DataZoomInsideComponent,
  GridComponent,
  MarkAreaComponent,
  MarkLineComponent,
  MarkPointComponent,
  TooltipComponent,
])

/** A figure in the summary that carries its line's key. */
interface SummaryKey {
  text: string
  color: string
  dashed?: boolean
}

const props = withDefaults(
  defineProps<{
    title: string
    summary?: string
    keys?: SummaryKey[]
    option: EChartsOption
    tags: ChartTag[]
  }>(),
  { summary: '', keys: () => [] },
)

const chart = useTemplateRef('chart')
const frame = useTemplateRef('frame')
// A clicked trade tag holds the tooltip on its bar, where hovering a crowd of tags cannot.
// The hold lasts while the chart has focus.
const pinned = ref<number | null>(null)
const bars = computed(() => [...new Set(props.tags.map((tag) => tag.index))].sort((a, b) => a - b))

// Tags only appear with the asset line, the chart's first series.
const showTip = (index: number) =>
  chart.value?.dispatchAction({ type: 'showTip', seriesIndex: 0, dataIndex: index })

// vue-echarts only takes partial options in manual mode, so the hold, which touches just the tag
// series and the tooltip, goes to the instance itself.
const hold = (index: number | null) => {
  chart.value?.chart?.setOption(holdTrade(props.tags, index))
  pinned.value = index
}

const pin = (index: number) => {
  hold(index)
  showTip(index)
  frame.value?.focus({ preventScroll: true })
}

const unpin = () => {
  if (pinned.value === null) return
  hold(null)
  chart.value?.dispatchAction({ type: 'hideTip' })
  chart.value?.dispatchAction({ type: 'updateAxisPointer', currTrigger: 'leave' })
}

const tagIndex = (event: ECElementEvent) =>
  event.componentType === 'markPoint' ? (event.data as { coord: [number, number] }).coord[0] : null

const onClick = (event: ECElementEvent) => {
  const index = tagIndex(event)
  if (index === null) return unpin()
  return pinned.value === index ? unpin() : pin(index)
}

// A tag covers the line under it, so hovering one shows its own bar.
const onMouseover = (event: ECElementEvent) => {
  const index = tagIndex(event)
  if (index !== null && pinned.value === null) showTip(index)
}

// Clicks that land on no element never reach the chart's own click event.
const onBlankClick = (event: { target?: unknown }) => {
  if (!event.target) unpin()
}

const STEPS: Record<string, number> = { ArrowLeft: -1, ArrowRight: 1 }

/** ← and → move the hold to the previous or next trade, starting from either end. */
const onKeydown = (event: KeyboardEvent) => {
  if (event.key === 'Escape') return unpin()
  const step = STEPS[event.key]
  if (!step || !bars.value.length) return
  event.preventDefault()
  const at = pinned.value === null ? -1 : bars.value.indexOf(pinned.value)
  const next = at < 0 ? (step > 0 ? 0 : bars.value.length - 1) : at + step
  pin(bars.value[Math.min(bars.value.length - 1, Math.max(0, next))])
}

// A new option already carries a free tooltip and plain tags.
watch(
  () => props.option,
  () => (pinned.value = null),
)
</script>

<template>
  <Card as="figure" class="flex min-w-0 flex-col gap-2">
    <figcaption class="flex flex-wrap justify-between gap-x-3 gap-y-1 text-small">
      <span class="font-medium whitespace-nowrap">{{ title }}</span>
      <span v-if="keys.length" class="flex flex-wrap items-center gap-x-3.5 figures text-faint">
        <span v-for="key in keys" :key="key.text" class="inline-flex items-center gap-1.5">
          <LineKey :color="key.color" :dashed="key.dashed" />
          {{ key.text }}
        </span>
      </span>
      <span v-else class="figures text-faint">{{ summary }}</span>
    </figcaption>
    <!-- vue-echarts sizes itself to 100% of its parent, so the parent sets the height. -->
    <div
      ref="frame"
      class="h-64 rounded-lg"
      :tabindex="tags.length ? 0 : undefined"
      @keydown="onKeydown"
      @focusout="unpin"
    >
      <VChart
        ref="chart"
        :option="option"
        :update-options="{ replaceMerge: ['series'] }"
        autoresize
        :aria-label="t('report.chart', { title })"
        @click="onClick"
        @mouseover="onMouseover"
        @zr:click="onBlankClick"
      />
    </div>
  </Card>
</template>
