<script setup lang="ts">
import type { DeploymentRun } from '@/api/types'
import {
  Table,
  TableBody,
  TableCell,
  TableEmpty,
  TableHead,
  TableHeader,
  TableRow,
  TableSkeleton,
} from '@/components/ui/table'
import { t } from '@/i18n'
import { formatMoney, formatNumber, formatPercent, formatShares } from '@/lib/formatters'
import { noticeText } from '@/lib/notices'
import { orderStatus } from '@/lib/status'
import { backtestGap } from '@/lib/strategy'
import { useDeploymentRuns } from '@/queries/trading'

// A minute deployment trades many times a session, so its runs count the session's orders.
const props = defineProps<{ deploymentId: number; minute: boolean }>()

const runs = useDeploymentRuns(() => props.deploymentId)

// A rebalancing run's shares, from what it held to its target.
const shares = (run: DeploymentRun) =>
  run.target_shares === null
    ? ''
    : `${formatShares(run.held_shares)} → ${formatShares(run.target_shares)}`

// The run's trade fills at its executions, measured against the session's open.
const fill = (run: DeploymentRun) => {
  if (run.target_shares === null || run.target_shares === run.held_shares) return ''
  if (run.fill_price === null || run.open_price === null)
    return run.order_status ? orderStatus(run.order_status).label : t('runs.notSent')
  const slip = (run.fill_price / run.open_price - 1) * 10_000
  return t('runs.fill', {
    price: formatMoney(run.fill_price, 'USD'),
    slip: formatNumber(slip, 1, true),
  })
}

const result = (run: DeploymentRun) => {
  if (run.note) return noticeText(run.note)
  // A minute session is valued the morning after it.
  if (props.minute) return run.equity === null ? t('runs.trading') : ''
  return run.target_shares === null ? t('runs.held') : ''
}
</script>

<template>
  <Table class="figures">
    <TableHeader>
      <TableRow>
        <TableHead>{{ t('runs.session') }}</TableHead>
        <TableHead class="text-right">{{ t('runs.equity') }}</TableHead>
        <TableHead class="text-right">{{ t('runs.backtest') }}</TableHead>
        <TableHead class="text-right">{{ t('runs.gap') }}</TableHead>
        <TableHead v-if="minute" class="text-right">{{ t('runs.trades') }}</TableHead>
        <template v-else>
          <TableHead class="text-right">{{ t('runs.shares') }}</TableHead>
          <TableHead>{{ t('runs.filled') }}</TableHead>
        </template>
        <TableHead>{{ t('runs.result') }}</TableHead>
      </TableRow>
    </TableHeader>
    <TableBody>
      <TableRow v-for="run in runs.data.value ?? []" :key="run.session" class="max-lg:grid-cols-3">
        <TableCell class="max-lg:col-span-2 max-lg:font-medium">{{ run.session }}</TableCell>
        <TableCell :data-label="t('runs.equity')" class="text-right">
          {{ formatMoney(run.equity, 'USD') }}
        </TableCell>
        <TableCell :data-label="t('runs.backtest')" class="text-right">
          {{ formatMoney(run.replay_equity, 'USD') }}
        </TableCell>
        <TableCell :data-label="t('runs.gap')" class="text-right">
          {{ formatPercent(backtestGap(run.equity, run.replay_equity), { signed: true }) }}
        </TableCell>
        <TableCell
          v-if="minute"
          :data-label="t('runs.trades')"
          class="text-right font-medium max-lg:col-start-3 max-lg:row-start-1"
        >
          {{ formatNumber(run.filled_orders, 0) }}
          <span v-if="run.missed_orders" class="font-normal text-warning-ink">
            · {{ t('runs.notFilled', { n: formatNumber(run.missed_orders, 0) }) }}
          </span>
        </TableCell>
        <template v-else>
          <TableCell class="text-right font-medium max-lg:col-start-3 max-lg:row-start-1">
            {{ shares(run) }}
          </TableCell>
          <TableCell
            class="text-muted-foreground max-lg:col-span-3"
            :class="!fill(run) && 'max-lg:hidden'"
          >
            {{ fill(run) }}
          </TableCell>
        </template>
        <TableCell
          class="whitespace-normal max-lg:col-span-3"
          :class="[
            run.note ? 'text-warning-ink' : 'text-muted-foreground',
            !result(run) && 'max-lg:hidden',
          ]"
        >
          {{ result(run) }}
        </TableCell>
      </TableRow>
      <TableSkeleton v-if="runs.isPending.value" :columns="minute ? 6 : 7" />
      <TableEmpty v-else-if="!runs.data.value?.length" :colspan="minute ? 6 : 7">
        {{ minute ? t('runs.emptyMinute') : t('runs.empty') }}
      </TableEmpty>
    </TableBody>
  </Table>
</template>
