<script setup lang="ts">
import { computed, ref } from 'vue'

import type { ReportCandidate, ResearchReportView, SegmentName } from '@/api/types'
import ChipButton from '@/components/ChipButton.vue'
import HoverTip from '@/components/HoverTip.vue'
import InfoTip from '@/components/InfoTip.vue'
import LineKey from '@/components/LineKey.vue'
import SegmentedControl from '@/components/SegmentedControl.vue'
import SegmentChart from '@/components/report/SegmentChart.vue'
import { CardTitle } from '@/components/ui/card'
import { t } from '@/i18n'
import { formatPercent } from '@/lib/formatters'
import { candidateSegment, isMultiRound } from '@/lib/report'
import {
  assetName,
  buildSegmentOption,
  buildWalkForwardOption,
  type ChartMetric,
  type ChartPalette,
} from '@/lib/reportChart'
import { candidateLabel } from '@/lib/strategy'

/** The equity or drawdown curves: a daily study's rounds one after another, then the candidates
 * the legend shows, in and out of sample. */
const props = defineProps<{
  report: ResearchReportView
  candidates: ReportCandidate[]
  colors: Map<string, string>
  palette: ChartPalette
  /** The candidates on the curves. */
  visible: string[]
}>()
const emit = defineEmits<{ toggle: [candidateId: string] }>()

const showAsset = ref(true)
const showBenchmark = ref(true)
const metric = ref<ChartMetric>('equity')
const metrics = computed(() =>
  (['equity', 'drawdown'] as const).map((value) => ({ value, label: t(`report.${value}`) })),
)

const signed = (value: number) => formatPercent(value, { signed: true })

const walkForward = computed(() => {
  const walk = props.report.walk_forward
  if (!walk || !isMultiRound(props.report)) return null
  const plot = buildWalkForwardOption(props.report, metric.value, props.palette)
  const { symbol, benchmark_symbol: benchmark } = props.report
  const m = walk.metrics
  // Away from the legend, its figures carry their lines' keys.
  const keys = [
    { text: signed(m.total_return), color: props.palette.walkForward },
    { text: `${symbol} ${signed(m.asset_buy_and_hold_return)}`, color: props.palette.asset },
    ...(m.benchmark_return !== null && benchmark
      ? [
          {
            text: `${benchmark} ${signed(m.benchmark_return)}`,
            color: props.palette.benchmark,
            dashed: true,
          },
        ]
      : []),
  ]
  return plot && { ...plot, keys }
})

const legend = computed(() => {
  const benchmark = props.report.benchmark_symbol
  return [
    ...props.candidates.map((candidate) => ({
      key: candidate.id,
      label: candidateLabel(candidate),
      color: props.colors.get(candidate.id)!,
      dashed: false,
      pressed: props.visible.includes(candidate.id),
      toggle: () => emit('toggle', candidate.id),
    })),
    {
      key: 'asset',
      label: assetName(props.report),
      color: props.palette.asset,
      dashed: false,
      pressed: showAsset.value,
      toggle: () => (showAsset.value = !showAsset.value),
    },
    ...(benchmark
      ? [
          {
            key: 'benchmark',
            label: benchmark,
            color: props.palette.benchmark,
            dashed: true,
            pressed: showBenchmark.value,
            toggle: () => (showBenchmark.value = !showBenchmark.value),
          },
        ]
      : []),
  ]
})

// The candidates' charts cover only the last round, so a daily study's titles name it.
const title = (segment: SegmentName) => {
  const name = segment === 'training' ? t('report.inSample') : t('report.outOfSampleSegment')
  return isMultiRound(props.report)
    ? `${t('report.round', { n: props.report.walk_forward!.rounds.length })} · ${name}`
    : name
}

const segments = computed(() => {
  const { symbol, benchmark_symbol: benchmark } = props.report
  const single =
    props.visible.length === 1
      ? props.candidates.find((candidate) => candidate.id === props.visible[0])
      : undefined
  const state = {
    visible: props.visible,
    showAsset: showAsset.value,
    showBenchmark: showBenchmark.value,
    metric: metric.value,
  }
  return (['training', 'test'] as const).flatMap((segment) => {
    const chart = buildSegmentOption(props.report, segment, state, props.colors, props.palette)
    if (!chart) return []
    const m = single && candidateSegment(single, segment)?.metrics
    const summary = m
      ? [
          signed(m.total_return),
          `${symbol} ${signed(m.asset_buy_and_hold_return)}`,
          ...(m.benchmark_return !== null && benchmark
            ? [`${benchmark} ${signed(m.benchmark_return)}`]
            : []),
        ].join(' · ')
      : t('report.strategiesShown', props.visible.length)
    return [{ key: segment, title: title(segment), summary, ...chart }]
  })
})
const hasTrades = computed(() =>
  [walkForward.value, ...segments.value].some((chart) => chart?.tags.length),
)
</script>

<template>
  <section v-if="segments.length" aria-labelledby="curves" class="flex flex-col gap-3">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <CardTitle id="curves" class="flex items-center gap-1.5">
        {{ t('report.curves') }}
        <InfoTip v-if="hasTrades" :label="t('report.curves')" :text="t('report.tradeKeys')" />
      </CardTitle>
      <SegmentedControl v-model="metric" :options="metrics" :label="t('report.metric')" />
    </div>
    <SegmentChart
      v-if="walkForward"
      :title="t('report.outOfSampleSegment')"
      :keys="walkForward.keys"
      :option="walkForward.option"
      :tags="walkForward.tags"
    />
    <!-- The legend drives only the candidates' charts, so it sits apart from the walk-forward. -->
    <div
      role="group"
      :aria-label="t('report.series')"
      class="flex flex-wrap gap-2"
      :class="walkForward && 'mt-5'"
    >
      <HoverTip v-for="item in legend" :key="item.key" :text="item.label">
        <ChipButton
          :pressed="item.pressed"
          class="max-w-[calc(50%-0.25rem)]"
          :style="item.pressed ? { borderColor: item.color } : undefined"
          @click="item.toggle"
        >
          <LineKey :color="item.color" :dashed="item.dashed" />
          <span class="truncate">{{ item.label }}</span>
        </ChipButton>
      </HoverTip>
    </div>
    <div class="grid grid-cols-[repeat(auto-fit,minmax(min(100%,420px),1fr))] gap-4">
      <SegmentChart
        v-for="segment in segments"
        :key="segment.key"
        :title="segment.title"
        :summary="segment.summary"
        :option="segment.option"
        :tags="segment.tags"
      />
    </div>
  </section>
</template>
