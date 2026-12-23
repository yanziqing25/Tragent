<script setup lang="ts">
import { ChevronDown } from '@lucide/vue'
import { computed } from 'vue'

import type { ReportCandidate, ResearchReportView } from '@/api/types'
import HoverTip from '@/components/HoverTip.vue'
import RoundBadge from '@/components/report/RoundBadge.vue'
import RuleSides from '@/components/report/RuleSides.vue'
import { Card } from '@/components/ui/card'
import {
  Table,
  TableBody,
  TableCell,
  TableDetail,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { t } from '@/i18n'
import {
  displayTimestamp,
  formatMoney,
  formatNumber,
  formatPercent,
  signTone,
} from '@/lib/formatters'
import { candidateSegment, isMultiRound, tradeBuys } from '@/lib/report'
import { candidateLabel } from '@/lib/strategy'

/** Every candidate's results; the open one shows its rule and every trade it made. */
const props = defineProps<{
  report: ResearchReportView
  /** The report's candidates in order; the summary above the table describes the first. */
  candidates: ReportCandidate[]
  colors: Map<string, string>
  openId: string | null
}>()
const emit = defineEmits<{ toggle: [candidateId: string] }>()

const rows = computed(() =>
  props.candidates.map((candidate) => ({
    candidate,
    training: candidateSegment(candidate, 'training'),
    test: candidateSegment(candidate, 'test'),
  })),
)

// The candidates' test segment: a daily study's last round, or a minute study's one test.
const testTitle = computed(() =>
  isMultiRound(props.report)
    ? t('report.round', { n: props.report.walk_forward!.rounds.length })
    : t('report.outOfSampleSegment'),
)

const lockedRounds = (candidateId: string) =>
  isMultiRound(props.report)
    ? props.report.walk_forward!.rounds.filter((round) => round.candidate_id === candidateId)
    : []

// Each segment's trades under its own heading, with what they realized together.
const ledgers = (candidate: ReportCandidate) =>
  candidate.segments
    .filter((segment) => segment.trades.length)
    .map((segment) => ({
      key: segment.segment,
      title: segment.segment === 'training' ? t('report.inSample') : testTitle.value,
      realized: segment.trades.reduce((sum, trade) => sum + (trade.realized_profit ?? 0), 0),
      trades: segment.trades.map((trade) => ({
        ...trade,
        when:
          props.report.bar_interval === '1d'
            ? trade.date.slice(0, 10)
            : t('report.eastern', { range: displayTimestamp(trade.date, '1m') }),
      })),
    }))
</script>

<template>
  <Card pad="flush">
    <Table class="figures">
      <TableHeader>
        <TableRow class="border-0 hover:bg-transparent">
          <TableHead rowspan="2" class="border-b border-border align-bottom">
            {{ t('report.table.strategy') }}
          </TableHead>
          <TableHead class="h-auto pt-2.5 text-right text-foreground">
            {{ t('report.inSample') }}
          </TableHead>
          <TableHead
            colspan="5"
            class="h-auto border-l border-hairline pt-2.5 pl-7 text-foreground"
          >
            {{ testTitle }}
          </TableHead>
          <TableHead rowspan="2" class="w-10 border-b border-border" />
        </TableRow>
        <TableRow class="border-border hover:bg-transparent">
          <TableHead class="h-auto pb-2.5 text-right font-normal">
            {{ t('report.table.return') }}
          </TableHead>
          <TableHead class="h-auto border-l border-hairline pb-2.5 pl-7 text-right font-normal">
            {{ t('report.table.return') }}
          </TableHead>
          <TableHead class="h-auto pb-2.5 text-right font-normal">
            {{ t('report.table.sharpe') }}
          </TableHead>
          <TableHead class="h-auto pb-2.5 text-right font-normal">
            {{ t('report.table.maxDrawdown') }}
          </TableHead>
          <TableHead class="h-auto pb-2.5 text-right font-normal">
            {{ t('report.table.trades') }}
          </TableHead>
          <TableHead class="h-auto pb-2.5 text-right font-normal">
            {{ t('report.table.exposure') }}
          </TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        <template v-for="{ candidate, training, test } in rows" :key="candidate.id">
          <TableRow
            class="cursor-pointer max-lg:grid-cols-[repeat(3,minmax(0,1fr))_0.875rem]"
            :class="openId === candidate.id && 'bg-surface'"
            @click="emit('toggle', candidate.id)"
          >
            <TableCell class="max-w-85 font-sans font-medium max-lg:col-span-2 max-lg:max-w-none">
              <button
                type="button"
                :aria-expanded="openId === candidate.id"
                class="flex cursor-pointer items-center gap-2 text-left"
              >
                <span
                  aria-hidden="true"
                  class="size-2 shrink-0 rounded-sm"
                  :style="{ background: colors.get(candidate.id) }"
                />
                {{ candidateLabel(candidate) }}
                <span
                  v-if="candidate.id === report.selected_candidate_id"
                  class="inline-flex h-5 shrink-0 items-center text-xs font-medium text-success-ink"
                >
                  {{ t('common.selected') }}
                </span>
                <HoverTip
                  v-for="{ round } in lockedRounds(candidate.id)"
                  :key="round"
                  :text="t('report.lockedInRound', { n: round })"
                >
                  <RoundBadge
                    :round="round"
                    class="transition-colors duration-150 hover:bg-border hover:text-foreground"
                  />
                </HoverTip>
              </button>
            </TableCell>
            <TableCell
              :data-label="t('report.table.inSampleReturn')"
              class="text-right max-lg:col-start-1"
              :class="signTone(training?.metrics.total_return)"
            >
              {{ formatPercent(training?.metrics.total_return, { signed: true }) }}
            </TableCell>
            <template v-if="test">
              <TableCell
                class="border-l border-hairline pl-7 text-right font-semibold max-lg:col-start-3 max-lg:row-start-1 max-lg:self-start max-lg:border-0"
                :class="signTone(test.metrics.total_return)"
              >
                {{ formatPercent(test.metrics.total_return, { signed: true }) }}
              </TableCell>
              <TableCell
                :data-label="t('report.table.sharpe')"
                class="text-right max-lg:col-start-2"
              >
                {{ formatNumber(test.metrics.sharpe_ratio) }}
              </TableCell>
              <TableCell
                :data-label="t('report.table.maxDrawdown')"
                class="text-right max-lg:col-start-3"
              >
                {{ formatPercent(test.metrics.max_drawdown) }}
              </TableCell>
              <TableCell
                :data-label="t('report.table.trades')"
                class="text-right max-lg:col-start-1"
              >
                {{ test.metrics.trade_count }}
              </TableCell>
              <TableCell
                :data-label="t('report.table.exposure')"
                class="text-right max-lg:col-start-2"
              >
                {{ formatPercent(test.mean_exposure, { digits: 1 }) }}
              </TableCell>
            </template>
            <TableCell
              v-else
              colspan="5"
              class="border-l border-hairline pl-7 text-faint max-lg:col-start-3 max-lg:row-start-1 max-lg:self-start max-lg:border-0 max-lg:text-right"
            >
              {{ t('report.table.notTested') }}
            </TableCell>
            <TableCell
              class="text-right max-lg:col-start-4 max-lg:row-start-1 max-lg:self-start max-lg:pt-1"
            >
              <ChevronDown
                aria-hidden="true"
                class="ml-auto size-3.5 text-faint transition-transform duration-200"
                :class="openId === candidate.id && 'rotate-180'"
              />
            </TableCell>
          </TableRow>
          <TableDetail
            :open="openId === candidate.id"
            :colspan="8"
            class="flex flex-col gap-4 pt-1 pr-4 pb-4 pl-8 whitespace-normal max-lg:pl-4"
          >
            <div
              v-if="candidate !== candidates[0] && (candidate.hypothesis || candidate.rule)"
              class="flex flex-wrap gap-x-10 gap-y-3"
            >
              <p v-if="candidate.hypothesis" class="min-w-0 flex-[999_1_420px] text-prose">
                {{ candidate.hypothesis }}
              </p>
              <RuleSides
                v-if="candidate.rule"
                :rule="candidate.rule"
                class="min-w-0 flex-[1_1_300px]"
              />
            </div>
            <div v-for="ledger in ledgers(candidate)" :key="ledger.key" class="flex flex-col">
              <div class="flex items-baseline gap-2.5 pb-1.5 text-small">
                <span class="font-medium">{{ ledger.title }}</span>
                <span class="text-muted-foreground">
                  {{ t('report.ledger.count', ledger.trades.length) }}
                </span>
                <span class="ml-auto text-muted-foreground">
                  {{ t('report.ledger.realized') }}
                  <strong class="font-semibold" :class="signTone(ledger.realized)">
                    {{ formatMoney(ledger.realized, 'USD', true) }}
                  </strong>
                </span>
              </div>
              <Table class="max-h-80 [--stack-padding:0.5rem_0]">
                <TableHeader class="sticky top-0 bg-surface">
                  <TableRow>
                    <TableHead class="h-auto py-1.5 font-normal first:pl-0">
                      {{ t('report.ledger.date') }}
                    </TableHead>
                    <TableHead class="h-auto py-1.5 font-normal">
                      {{ t('report.ledger.action') }}
                    </TableHead>
                    <TableHead class="h-auto py-1.5 text-right font-normal">
                      {{ t('common.quantity') }} × {{ t('common.price') }}
                    </TableHead>
                    <TableHead class="h-auto py-1.5 text-right font-normal">{{
                      t('report.ledger.cost')
                    }}</TableHead>
                    <TableHead class="h-auto py-1.5 text-right font-normal last:pr-0">{{
                      t('report.ledger.realized')
                    }}</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  <TableRow
                    v-for="(trade, index) in ledger.trades"
                    :key="index"
                    class="text-right max-lg:grid-cols-[auto_minmax(0,1fr)_auto]"
                  >
                    <TableCell class="py-1.5 text-left whitespace-nowrap first:pl-0">{{
                      trade.when
                    }}</TableCell>
                    <TableCell
                      class="py-1.5 text-left font-medium whitespace-nowrap"
                      :class="tradeBuys(trade.action) ? 'text-success-ink' : 'text-destructive-ink'"
                    >
                      {{ t(`report.ledger.actions.${trade.action}`) }}
                    </TableCell>
                    <TableCell
                      class="py-1.5 whitespace-nowrap max-lg:col-span-2 max-lg:row-start-2 max-lg:text-left"
                    >
                      <span class="text-faint">{{ formatNumber(trade.quantity, 3) }} ×</span>
                      {{ formatMoney(trade.price, 'USD') }}
                    </TableCell>
                    <TableCell
                      :data-label="t('report.ledger.cost')"
                      class="py-1.5 text-muted-foreground max-lg:col-start-3 max-lg:row-start-2"
                    >
                      {{ formatMoney(trade.trading_cost, 'USD') }}
                    </TableCell>
                    <TableCell
                      class="py-1.5 last:pr-0 max-lg:col-start-3 max-lg:row-start-1"
                      :class="
                        trade.realized_profit === null
                          ? 'text-faint'
                          : signTone(trade.realized_profit)
                      "
                    >
                      {{ formatMoney(trade.realized_profit, 'USD', true) }}
                    </TableCell>
                  </TableRow>
                </TableBody>
              </Table>
            </div>
            <p
              v-if="candidate.segments.every((segment) => !segment.trades.length)"
              class="text-muted-foreground"
            >
              {{ t('report.ledger.none') }}
            </p>
          </TableDetail>
        </template>
      </TableBody>
    </Table>
  </Card>
</template>
