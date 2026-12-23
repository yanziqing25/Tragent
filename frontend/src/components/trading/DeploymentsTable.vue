<script setup lang="ts">
import { computed, ref } from 'vue'
import { ChevronDown } from '@lucide/vue'

import type { DeploymentView } from '@/api/types'
import LineKey from '@/components/LineKey.vue'
import SegmentedControl from '@/components/SegmentedControl.vue'
import StatusBadge from '@/components/StatusBadge.vue'
import TextLink from '@/components/TextLink.vue'
import DeploymentRuns from '@/components/trading/DeploymentRuns.vue'
import EquitySpark from '@/components/trading/EquitySpark.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import {
  Table,
  TableBody,
  TableCell,
  TableDetail,
  TableEmpty,
  TableHead,
  TableHeader,
  TableRow,
  TableSkeleton,
} from '@/components/ui/table'
import { t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { formatMoney, formatPercent, formatShares, signTone } from '@/lib/formatters'
import { noticeText } from '@/lib/notices'
import { deploymentStatus } from '@/lib/status'
import { backtestGap, deployedStrategyLabel } from '@/lib/strategy'
import { useDeploymentAction, type DeploymentAction } from '@/queries/trading'

/** Every deployment with what it can be told to do; undefined while they load. */
const props = defineProps<{ deployments?: DeploymentView[] }>()

// The bars whose deployments the table lists.
type Bars = 'all' | DeploymentView['policy']['bar_interval']
const bars = ref<Bars>('all')
const barOptions = computed(() =>
  (
    [
      ['all', t('strategies.allBars')],
      ['1d', t('task.goal.daily')],
      ['1m', t('task.goal.minute')],
    ] as const
  ).map(([value, label]) => ({ value, label })),
)
const shown = computed(() =>
  props.deployments?.filter((d) => bars.value === 'all' || d.policy.bar_interval === bars.value),
)

const command = useDeploymentAction()
// The deployment whose Stop choice is showing, and the one whose runs are open.
const stopping = ref<number | null>(null)
const open = ref<number | null>(null)

const send = async (id: number, action: DeploymentAction) => {
  // A refusal shows above the table.
  await command.mutateAsync({ id, action }).catch(() => {})
  stopping.value = null
}

/** Whether this button is the one pressed, which waits until the table shows what it did. */
const waiting = (id: number, action: DeploymentAction) =>
  command.isLoading.value &&
  command.variables.value?.id === id &&
  command.variables.value.action === action

// A working buy can fill while stopping even if the last snapshot was flat.
const stop = (deployment: DeploymentView) => {
  if (deployment.shares) stopping.value = deployment.id
  else void send(deployment.id, 'stop-and-close')
}

const avoidedEvents = (policy: DeploymentView['policy']) =>
  [
    policy.avoid_earnings && t('task.goal.avoidEarnings'),
    policy.avoid_fed_decisions && t('task.goal.avoidFed'),
  ].filter((label): label is string => Boolean(label))

/** Why the latest run held back, or the order of it that went unfilled and why. */
const lastRunNote = (deployment: DeploymentView): string | null => {
  const session = deployment.last_session
  if (deployment.last_note) {
    return t('strategies.lastRun', { session, note: noticeText(deployment.last_note) })
  }
  const missed = deployment.missed_order
  if (!missed) return null
  const order = t('strategies.missedOrder', {
    session,
    side: t(`report.ledger.actions.${missed.side}`),
    quantity: formatShares(missed.quantity),
  })
  return missed.error ? `${order} · ${noticeText(missed.error)}` : order
}

const pnl = (deployment: DeploymentView) =>
  deployment.equity === null ? null : deployment.equity - deployment.capital
</script>

<template>
  <Alert v-if="command.error.value" variant="destructive">
    {{ errorMessage(command.error.value) }}
  </Alert>
  <SegmentedControl
    v-if="deployments"
    v-model="bars"
    :options="barOptions"
    :label="t('task.goal.bars')"
    class="animate-rise self-start [animation-delay:70ms]"
  />
  <Card pad="flush" class="animate-rise overflow-x-auto [animation-delay:80ms]">
    <Table class="figures">
      <TableHeader>
        <TableRow>
          <TableHead>{{ t('report.table.strategy') }}</TableHead>
          <TableHead>
            <span class="inline-flex items-center gap-3">
              <span class="inline-flex items-center gap-1.5">
                <LineKey color="var(--color-brand)" />
                {{ t('strategies.live') }}
              </span>
              <span class="inline-flex items-center gap-1.5">
                <LineKey color="var(--color-faint)" dashed />
                {{ t('runs.backtest') }}
              </span>
            </span>
          </TableHead>
          <TableHead class="text-right">{{ t('strategies.capital') }}</TableHead>
          <TableHead class="text-right">{{ t('strategies.equity') }}</TableHead>
          <TableHead class="text-right">{{ t('strategies.pnl') }}</TableHead>
          <TableHead class="text-right">{{ t('strategies.vsBacktest') }}</TableHead>
          <TableHead class="text-right">{{ t('strategies.positions') }}</TableHead>
          <TableHead />
        </TableRow>
      </TableHeader>
      <TableBody>
        <template v-for="deployment in shown" :key="deployment.id">
          <TableRow
            class="max-lg:grid-cols-[minmax(0,1fr)_auto]"
            :class="open === deployment.id && 'bg-surface'"
          >
            <TableCell>
              <div class="flex flex-wrap items-center gap-x-2 gap-y-1">
                <TextLink tone="brand" as-child class="text-md font-semibold">
                  <RouterLink :to="{ name: 'task', params: { threadId: deployment.thread_id } }">
                    {{ deployment.policy.symbol }}
                  </RouterLink>
                </TextLink>
                <StatusBadge :tone="deploymentStatus(deployment.status).tone">
                  {{ deploymentStatus(deployment.status).label }}
                </StatusBadge>
              </div>
              <span class="font-sans text-muted-foreground"
                >{{ t(`brokers.names.${deployment.broker}`) }} ·
                {{ deployedStrategyLabel(deployment.policy)
                }}<span
                  v-if="bars === 'all' && deployment.policy.bar_interval === '1m'"
                  class="font-medium text-foreground"
                >
                  · {{ t('task.goal.minute') }}</span
                ><span
                  v-for="avoided in avoidedEvents(deployment.policy)"
                  :key="avoided"
                  class="font-medium text-foreground"
                >
                  · {{ avoided }}</span
                ></span
              >
              <p v-if="deployment.earnings_unknown" class="mt-1 whitespace-normal text-warning-ink">
                {{ t('strategies.earningsUnknown') }}
              </p>
              <p v-if="lastRunNote(deployment)" class="mt-1 whitespace-normal text-warning-ink">
                {{ lastRunNote(deployment) }}
              </p>
            </TableCell>
            <TableCell class="py-2 max-lg:col-span-2 max-lg:row-start-2">
              <EquitySpark :deployment="deployment" class="max-lg:h-10 max-lg:w-full" />
            </TableCell>
            <TableCell
              :data-label="t('strategies.capital')"
              class="text-right text-muted-foreground"
            >
              {{ formatMoney(deployment.capital, 'USD') }}
            </TableCell>
            <TableCell :data-label="t('strategies.equity')" class="text-right">
              {{ formatMoney(deployment.equity, 'USD') }}
            </TableCell>
            <TableCell
              class="text-right transition-colors duration-300 max-lg:col-start-2 max-lg:row-start-1 max-lg:self-start max-lg:font-semibold"
              :class="signTone(pnl(deployment))"
            >
              {{ formatMoney(pnl(deployment), 'USD', true) }}
            </TableCell>
            <TableCell :data-label="t('strategies.vsBacktest')" class="text-right">
              {{
                formatPercent(backtestGap(deployment.equity, deployment.replay_equity), {
                  signed: true,
                })
              }}
            </TableCell>
            <TableCell :data-label="t('strategies.positions')" class="text-right">
              {{ formatShares(deployment.shares) }} {{ deployment.policy.symbol }}
            </TableCell>
            <!-- The stop choice is wider than the column, so only it may take a second line. -->
            <TableCell
              class="py-2 text-right max-lg:col-span-2 max-lg:flex max-lg:flex-wrap max-lg:items-center max-lg:gap-2"
              :class="stopping !== deployment.id && 'whitespace-nowrap'"
            >
              <template v-if="stopping === deployment.id">
                <Button
                  size="sm"
                  variant="ghost"
                  :disabled="command.isLoading.value"
                  @click="stopping = null"
                >
                  {{ t('common.cancel') }}
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  :disabled="command.isLoading.value"
                  :loading="waiting(deployment.id, 'stop')"
                  @click="send(deployment.id, 'stop')"
                >
                  {{ t('strategies.keepShares') }}
                </Button>
                <Button
                  size="sm"
                  variant="danger"
                  :disabled="command.isLoading.value"
                  :loading="waiting(deployment.id, 'stop-and-close')"
                  @click="send(deployment.id, 'stop-and-close')"
                >
                  {{
                    t('strategies.closeShares', { n: formatShares(Math.abs(deployment.shares)) })
                  }}
                </Button>
              </template>
              <template v-else-if="deployment.status !== 'stopped'">
                <Button
                  size="sm"
                  variant="ghost"
                  :disabled="command.isLoading.value"
                  :loading="
                    waiting(deployment.id, deployment.status === 'active' ? 'pause' : 'resume')
                  "
                  @click="send(deployment.id, deployment.status === 'active' ? 'pause' : 'resume')"
                >
                  {{
                    deployment.status === 'active' ? t('strategies.pause') : t('strategies.resume')
                  }}
                </Button>
                <Button
                  size="sm"
                  variant="danger"
                  :disabled="command.isLoading.value"
                  :loading="waiting(deployment.id, 'stop-and-close')"
                  @click="stop(deployment)"
                >
                  {{ t('strategies.stop') }}
                </Button>
              </template>
              <Button
                size="icon-sm"
                variant="ghost"
                class="align-middle max-lg:ml-auto"
                :aria-label="
                  deployment.policy.bar_interval === '1m'
                    ? t('task.goal.sessions')
                    : t('strategies.dailyRuns')
                "
                :aria-expanded="open === deployment.id"
                @click="open = open === deployment.id ? null : deployment.id"
              >
                <ChevronDown
                  class="transition-transform duration-200"
                  :class="open === deployment.id && 'rotate-180'"
                />
              </Button>
            </TableCell>
          </TableRow>
          <TableDetail :open="open === deployment.id" :colspan="8">
            <DeploymentRuns
              :deployment-id="deployment.id"
              :minute="deployment.policy.bar_interval === '1m'"
            />
          </TableDetail>
        </template>
        <TableSkeleton v-if="!shown" :columns="8" />
        <TableEmpty v-else-if="!shown.length" :colspan="8">
          {{ t('strategies.noneShown') }}
        </TableEmpty>
      </TableBody>
    </Table>
  </Card>
</template>
