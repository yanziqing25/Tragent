<script setup lang="ts">
import { computed } from 'vue'
import { Check } from '@lucide/vue'

import type { ReportCandidate, ResearchReportView } from '@/api/types'
import HeroFigure from '@/components/HeroFigure.vue'
import DeployForm from '@/components/report/DeployForm.vue'
import RoundBadge from '@/components/report/RoundBadge.vue'
import RuleSides from '@/components/report/RuleSides.vue'
import { Card } from '@/components/ui/card'
import { t } from '@/i18n'
import { formatNumber, formatPercent, signTone } from '@/lib/formatters'
import { candidateSegment, isMultiRound, type Outcome } from '@/lib/report'
import { assetName, type ChartPalette } from '@/lib/reportChart'
import { candidateLabel } from '@/lib/strategy'

/** The candidate the study locked: how it did against holding the asset and the benchmark, why it
 * should work, its rule, and a way to deploy it once it is selected. */
const props = defineProps<{
  report: ResearchReportView
  candidate: ReportCandidate
  color: string
  palette: ChartPalette
  threadId: string
  /** Why it was not selected, or null when it was. */
  outcome: Outcome | null
}>()

const symbol = computed(() => props.report.symbol)
const benchmark = computed(() => props.report.benchmark_symbol)
const rounds = computed(() => props.report.walk_forward?.rounds ?? [])
const multiRound = computed(() => isMultiRound(props.report))

// The study's out-of-sample result once its last round is locked: a daily study's rounds traded
// one after another, or a minute study's one test.
const headline = computed(
  () => props.report.walk_forward ?? candidateSegment(props.candidate, 'training'),
)
const label = computed(() => {
  if (!props.report.walk_forward) return t('report.table.inSampleReturn')
  if (!multiRound.value) return t('report.table.outOfSampleReturn')
  return t('report.outOfSampleSpan', {
    start: rounds.value[0].start.slice(0, 10),
    end: rounds.value[rounds.value.length - 1].end.slice(0, 10),
  })
})

// How far the result lands from the benchmark and from holding the asset.
const edges = computed(() => {
  const m = headline.value?.metrics
  if (!m) return []
  const points = (other: number) =>
    t('report.points', { points: formatNumber((m.total_return - other) * 100, 2, true) })
  return [
    ...(m.benchmark_return !== null && benchmark.value
      ? [
          {
            label: t('report.vsBenchmark', { symbol: benchmark.value }),
            value: points(m.benchmark_return),
          },
        ]
      : []),
    {
      label: t('report.vsHold', { symbol: symbol.value }),
      value: points(m.asset_buy_and_hold_return),
    },
  ]
})

const comparison = computed(() => {
  const m = headline.value?.metrics
  if (!m) return []
  const rows = [
    {
      label: multiRound.value ? t('report.walkForward') : candidateLabel(props.candidate),
      value: m.total_return,
      color: multiRound.value ? props.palette.walkForward : props.color,
    },
    {
      label: assetName(props.report),
      value: m.asset_buy_and_hold_return,
      color: props.palette.asset,
    },
  ]
  if (m.benchmark_return !== null && benchmark.value)
    rows.push({
      label: benchmark.value,
      value: m.benchmark_return,
      color: props.palette.benchmark,
    })
  const largest = Math.max(...rows.map((row) => Math.abs(row.value)), 1e-9)
  return rows.map((row, index) => ({
    ...row,
    text: formatPercent(row.value, { signed: true }),
    width: `${(Math.abs(row.value) / largest) * 100}%`,
    delay: `${200 + index * 100}ms`,
  }))
})

// Each round: its window, the candidate it locked, and how both it and the symbol did there.
const roundCells = computed(() =>
  rounds.value.map((round) => {
    const candidate = props.report.candidates.find((item) => item.id === round.candidate_id)
    return {
      round: round.round,
      window: `${round.start.slice(0, 10)} → ${round.end.slice(0, 10)}`,
      rule: candidate ? candidateLabel(candidate) : '',
      change: round.metrics.total_return,
      hold: formatPercent(round.metrics.asset_buy_and_hold_return, { signed: true }),
      last: round.round === rounds.value.length,
    }
  }),
)

const stats = computed(() => {
  if (!headline.value) return []
  const { metrics: m, mean_exposure } = headline.value
  return [
    { label: t('report.stats.sharpe'), value: formatNumber(m.sharpe_ratio) },
    { label: t('report.stats.maxDrawdown'), value: formatPercent(m.max_drawdown) },
    { label: t('report.stats.trades'), value: String(m.trade_count) },
    { label: t('report.stats.exposure'), value: formatPercent(mean_exposure, { digits: 1 }) },
  ]
})
</script>

<template>
  <Card as="section" pad="flush" raised class="figures">
    <div class="flex flex-col gap-4.5 p-5 sm:px-7 sm:pt-5.5 sm:pb-6">
      <div class="flex flex-wrap items-center gap-2.5">
        <h2 class="font-sans text-lg font-semibold">{{ candidateLabel(candidate) }}</h2>
        <span
          v-if="!outcome"
          class="inline-flex h-5.5 animate-pop items-center gap-1 text-small font-medium text-success-ink"
        >
          <Check class="size-3" :stroke-width="3" />
          {{ t('report.criticAccepted') }}
        </span>
      </div>
      <p
        v-if="outcome"
        class="-mt-2"
        :class="outcome.tone === 'danger' ? 'text-destructive-ink' : 'text-muted-foreground'"
      >
        {{ outcome.title }}
      </p>
      <div v-if="headline" class="flex flex-wrap items-end gap-x-10 gap-y-5">
        <HeroFigure
          :label="label"
          :value="formatPercent(headline.metrics.total_return, { signed: true })"
          :tone="signTone(headline.metrics.total_return)"
        >
          <dd class="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-small text-muted-foreground">
            <span v-for="edge in edges" :key="edge.label">
              {{ edge.label }}
              <strong class="font-semibold text-foreground">{{ edge.value }}</strong>
            </span>
          </dd>
        </HeroFigure>
        <div
          class="flex min-w-0 flex-[1_1_300px] flex-col gap-2.5 lg:border-l lg:border-hairline lg:pl-7"
        >
          <div
            v-for="row in comparison"
            :key="row.label"
            class="grid grid-cols-[120px_minmax(0,1fr)_64px] items-center gap-2.5 text-small"
          >
            <span class="truncate text-muted-foreground">{{ row.label }}</span>
            <span aria-hidden="true" class="h-2 rounded-full bg-muted">
              <span
                class="block h-full origin-left animate-grow rounded-full"
                :style="{ width: row.width, background: row.color, animationDelay: row.delay }"
              />
            </span>
            <span class="text-right font-semibold">{{ row.text }}</span>
          </div>
        </div>
      </div>
      <ol
        v-if="multiRound"
        :aria-label="t('report.rounds')"
        class="grid grid-cols-[repeat(auto-fit,minmax(240px,1fr))] gap-2.5"
      >
        <li
          v-for="(cell, index) in roundCells"
          :key="cell.round"
          class="flex min-w-0 animate-rise flex-col gap-1.5 rounded-lg border bg-surface px-3.5 py-3"
          :class="cell.last ? 'border-input' : 'border-hairline'"
          :style="{ animationDelay: `${120 + index * 50}ms` }"
        >
          <span class="flex items-center gap-2 text-xs text-faint">
            <RoundBadge :round="cell.round" />
            {{ cell.window }}
          </span>
          <span class="truncate font-sans font-medium">{{ cell.rule }}</span>
          <span class="flex items-baseline gap-2.5 text-small">
            <strong class="text-base font-semibold" :class="signTone(cell.change)">
              {{ formatPercent(cell.change, { signed: true }) }}
            </strong>
            <span class="text-faint">{{ symbol }} {{ cell.hold }}</span>
          </span>
        </li>
      </ol>
      <dl v-if="stats.length" class="flex flex-wrap gap-x-9 gap-y-2 border-t border-hairline pt-4">
        <div
          v-for="(stat, index) in stats"
          :key="stat.label"
          class="flex animate-rise items-baseline gap-2"
          :style="{ animationDelay: `${160 + index * 50}ms` }"
        >
          <dt class="text-small text-faint">{{ stat.label }}</dt>
          <dd class="text-lg font-semibold">{{ stat.value }}</dd>
        </div>
      </dl>
    </div>
    <div
      v-if="candidate.hypothesis || candidate.rule"
      class="flex flex-wrap gap-x-10 gap-y-4 border-t border-hairline px-5 py-4.5 sm:px-7"
    >
      <p v-if="candidate.hypothesis" class="min-w-0 flex-[999_1_420px] font-sans text-prose">
        {{ candidate.hypothesis }}
      </p>
      <RuleSides v-if="candidate.rule" :rule="candidate.rule" class="min-w-0 flex-[1_1_300px]" />
    </div>
    <DeployForm
      v-if="report.selected_candidate_id"
      :thread-id="threadId"
      :name="`${symbol} · ${candidateLabel(candidate)}`"
      :shorts="report.direction !== 'long'"
      :minute="report.bar_interval === '1m'"
    />
  </Card>
</template>
