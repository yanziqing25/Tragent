<script setup lang="ts">
import { computed, ref, watch } from 'vue'

import type { ResearchReportView } from '@/api/types'
import InfoTip from '@/components/InfoTip.vue'
import CandidateTable from '@/components/report/CandidateTable.vue'
import MarketContext from '@/components/report/MarketContext.vue'
import ReportCurves from '@/components/report/ReportCurves.vue'
import ReportSummary from '@/components/report/ReportSummary.vue'
import ReviewNotes from '@/components/report/ReviewNotes.vue'
import VerdictBanner from '@/components/report/VerdictBanner.vue'
import { CardTitle } from '@/components/ui/card'
import { locale, t } from '@/i18n'
import { formatNumber } from '@/lib/formatters'
import { candidateColors, INITIAL_CAPITAL, orderedCandidates, type Outcome } from '@/lib/report'
import { CHART_PALETTE } from '@/lib/reportChart'
import { useTheme } from '@/lib/theme'

/** A finished study, from what it selected down to what it read. */
const props = defineProps<{
  report: ResearchReportView
  threadId: string
  /** Why nothing was selected, or null for a selected strategy. */
  outcome: Outcome | null
}>()
const { isDark } = useTheme()

const candidates = computed(() => orderedCandidates(props.report))
const primary = computed(() => candidates.value[0])
const colors = computed(() => candidateColors(candidates.value, isDark.value))
const palette = computed(() => CHART_PALETTE[isDark.value ? 'dark' : 'light'])

// The legend and the candidate table share one selection.
const visible = ref<string[]>([])
const openId = ref<string | null>(null)

watch(
  () => primary.value?.id ?? null,
  (initial) => {
    visible.value = initial ? [initial] : []
    openId.value = initial
  },
  { immediate: true },
)

/** Showing a candidate on the curves opens its trades; hiding it hands them to the last one shown. */
const toggleCandidate = (id: string) => {
  if (!visible.value.includes(id)) {
    visible.value = [...visible.value, id]
    openId.value = id
    return
  }
  const rest = visible.value.filter((item) => item !== id)
  visible.value = rest
  if (openId.value === id) openId.value = rest[rest.length - 1] ?? null
}

/** Opening a candidate shows it alone on the curves, like picking it in the legend. */
const toggleOpen = (id: string) => {
  if (openId.value === id) {
    openId.value = null
    return
  }
  openId.value = id
  visible.value = [id]
}

// What the candidates' cash and trades start from, and what a short pays to borrow.
const capitalNote = computed(() =>
  [
    t('report.capitalNote', {
      capital: INITIAL_CAPITAL.toLocaleString(locale.value, {
        style: 'currency',
        currency: 'USD',
        maximumFractionDigits: 0,
      }),
    }),
    props.report.direction !== 'long'
      ? t('report.borrowNote', { bps: formatNumber(props.report.costs.borrow_bps, 0) })
      : '',
  ]
    .filter(Boolean)
    .join(' '),
)
</script>

<template>
  <ReportSummary
    v-if="primary"
    :report="report"
    :candidate="primary"
    :color="colors.get(primary.id)!"
    :palette="palette"
    :thread-id="threadId"
    :outcome="outcome"
    class="animate-rise [animation-delay:40ms]"
  />
  <VerdictBanner v-else-if="outcome" v-bind="outcome" class="animate-rise [animation-delay:40ms]" />
  <ReportCurves
    :report="report"
    :candidates="candidates"
    :colors="colors"
    :palette="palette"
    :visible="visible"
    class="animate-rise [animation-delay:140ms]"
    @toggle="toggleCandidate"
  />
  <section
    v-if="primary"
    aria-labelledby="candidates"
    class="flex animate-rise flex-col gap-3 [animation-delay:200ms]"
  >
    <CardTitle id="candidates" class="flex items-center gap-1.5">
      {{ t('report.allCandidates') }}
      <InfoTip :label="t('report.allCandidates')" :text="capitalNote" />
    </CardTitle>
    <CandidateTable
      :report="report"
      :candidates="candidates"
      :colors="colors"
      :open-id="openId"
      @toggle="toggleOpen"
    />
  </section>
  <ReviewNotes :report="report" class="animate-rise [animation-delay:260ms]" />
  <MarketContext
    v-if="report.market_context_summary || report.market_context_sources.length"
    :summary="report.market_context_summary"
    :sources="report.market_context_sources"
    class="animate-rise [animation-delay:320ms]"
  />
  <p class="border-t border-hairline pt-4 text-small text-faint">
    {{ t(report.bar_interval === '1m' ? 'report.minuteFootnote' : 'report.dailyFootnote') }}
    {{ t('report.simulated') }}
  </p>
</template>
