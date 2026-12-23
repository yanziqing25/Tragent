<script setup lang="ts">
import { computed, ref } from 'vue'
import { RotateCw } from '@lucide/vue'
import { useIntervalFn } from '@vueuse/core'

import type { AccountView } from '@/api/types'
import HeroFigure from '@/components/HeroFigure.vue'
import StatusBadge from '@/components/StatusBadge.vue'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { t } from '@/i18n'
import { endsSoon } from '@/lib/authorization'
import { formatDay, formatMoney, formatPercent, formatUpdated, signTone } from '@/lib/formatters'
import { noticeText } from '@/lib/notices'
import { useStatus } from '@/queries/status'

/** Whether an account is connected, what it is worth, and what it holds. */
const props = defineProps<{
  account: AccountView
  currency: string
  reconnecting: boolean
  refreshing: boolean
  /** IBKR refused the saved login, which another try cannot change. */
  loginRefused: boolean
}>()
const emit = defineEmits<{ reconnect: []; refresh: [] }>()

const connected = computed(() => props.account.connection.connected)
// A connected Gateway reports an error while it is without IBKR's market data.
const live = computed(() => connected.value && !props.account.connection.error)

// Held prices that stopped changing while the market trades: IBKR's feed has stalled, not the page.
const STALE_MS = 5 * 60_000
const status = useStatus()
const now = ref(Date.now())
useIntervalFn(() => (now.value = Date.now()), 30_000)
const staleMinutes = computed(() => {
  const pricedAt = props.account.priced_at
  if (!pricedAt || !live.value || status.data.value?.session !== 'regular') return null
  const quiet = now.value - Date.parse(pricedAt)
  return quiet >= STALE_MS ? Math.floor(quiet / 60_000) : null
})

const net = computed(() => props.account.balances?.net_liquidation ?? 0)
const balances = computed(() => {
  const values = props.account.balances
  return [
    { key: 'cash', value: values?.cash },
    { key: 'buying_power', value: values?.buying_power },
    { key: 'available_funds', value: values?.available_funds },
  ] as const
})

// The day's P&L, and its share of what the account was worth at the previous close.
const today = computed(() => {
  const amount = props.account.balances?.daily_pnl
  if (amount == null) return null
  const before = net.value - amount
  return { amount, ratio: before > 0 ? amount / before : null }
})

// Open profit across positions, and its share of what they cost.
const unrealized = computed(() => {
  const priced = props.account.positions.filter((p) => p.unrealized_pnl !== null)
  if (!priced.length) return null
  const amount = priced.reduce((sum, p) => sum + p.unrealized_pnl!, 0)
  const cost = priced.reduce<number | null>(
    (sum, p) =>
      sum === null || p.average_cost === null ? null : sum + p.average_cost * p.quantity,
    0,
  )
  return { amount, ratio: cost ? amount / Math.abs(cost) : null }
})

// The largest holdings each get a slice, the rest share one, and cash closes the bar.
const SLICES = [
  'bg-brand',
  'bg-blue-600 dark:bg-blue-400',
  'bg-blue-500',
  'bg-blue-400 dark:bg-blue-600',
  'bg-blue-300 dark:bg-blue-700',
  'bg-blue-200 dark:bg-blue-800',
]
const allocation = computed(() => {
  if (net.value <= 0) return []
  const held = props.account.positions
    .filter((p) => (p.market_value ?? 0) > 0)
    .sort((a, b) => b.market_value! - a.market_value!)
  const top = held.slice(0, SLICES.length)
  const rest = held.slice(SLICES.length).reduce((sum, p) => sum + p.market_value!, 0)
  const cash = props.account.balances?.cash ?? 0
  return [
    ...top.map((p, i) => ({
      key: p.symbol,
      label: p.symbol,
      value: p.market_value!,
      color: SLICES[i],
    })),
    { key: 'other', label: t('account.other'), value: rest, color: 'bg-blue-100 dark:bg-blue-900' },
    {
      key: 'cash',
      label: t('account.balances.cash'),
      value: cash,
      color: 'bg-zinc-300 dark:bg-zinc-600',
    },
  ]
    .filter((slice) => slice.value > 0)
    .map((slice) => ({ ...slice, share: slice.value / net.value }))
})
</script>

<template>
  <Card as="section" pad="hero" raised class="flex flex-col gap-6">
    <div class="flex flex-wrap items-center gap-x-3 gap-y-1.5">
      <StatusBadge
        :tone="reconnecting ? 'info' : live ? 'success' : 'warning'"
        :pulse="reconnecting"
        size="md"
      >
        {{
          reconnecting
            ? t(connected ? 'account.connectingData' : 'account.connecting')
            : live
              ? t('account.connected')
              : connected
                ? noticeText(account.connection.error!)
                : t('account.notConnected')
        }}
      </StatusBadge>
      <span class="font-medium">
        {{ account.broker === 'ibkr' ? account.username : t(`brokers.${account.broker}`) }}
      </span>
      <span v-if="account.balances" class="font-mono text-small text-muted-foreground">
        {{ account.balances.account_id }}
      </span>
      <Button
        v-if="account.broker === 'schwab'"
        variant="outline"
        size="sm"
        :loading="refreshing"
        @click="emit('refresh')"
      >
        <RotateCw />
        {{ t('history.sync') }}
      </Button>
      <span class="text-small text-faint">
        {{
          account.synced_at
            ? t('account.synced', { time: formatUpdated(account.synced_at) })
            : t('account.notSynced')
        }}
      </span>
      <span
        v-if="account.authorized_until"
        class="text-small"
        :class="endsSoon(account.authorized_until) ? 'text-warning-ink' : 'text-faint'"
      >
        {{ t('brokers.authorizedUntil', { date: formatDay(account.authorized_until) }) }}
      </span>
      <StatusBadge v-if="staleMinutes !== null" tone="warning" size="md">
        {{ t('account.stalePrices', { n: staleMinutes }) }}
      </StatusBadge>
      <span
        v-if="!connected && account.connection.error && !reconnecting"
        class="text-small text-warning-ink"
      >
        {{ noticeText(account.connection.error) }}
      </span>
      <Button
        v-if="account.broker === 'ibkr' && !live && !loginRefused"
        variant="outline"
        size="sm"
        class="ml-auto"
        :loading="reconnecting"
        @click="emit('reconnect')"
      >
        <RotateCw />
        {{
          reconnecting
            ? t(connected ? 'account.connecting' : 'account.loggingIn')
            : t('account.reconnect')
        }}
      </Button>
    </div>
    <div class="flex flex-wrap items-end gap-x-10 gap-y-5">
      <HeroFigure
        :label="t('account.balances.net_liquidation')"
        :value="formatMoney(account.balances?.net_liquidation, currency)"
      >
        <dd
          v-if="today || unrealized"
          class="mt-2 flex flex-wrap items-baseline gap-x-5 gap-y-1.5 figures text-small text-muted-foreground"
        >
          <span v-if="today" class="inline-flex items-baseline gap-2">
            {{ t('account.today') }}
            <strong
              class="text-base font-semibold transition-colors duration-300"
              :class="signTone(today.amount)"
            >
              {{ formatMoney(today.amount, currency, true) }}
            </strong>
            <span :class="signTone(today.amount)">
              {{ formatPercent(today.ratio, { signed: true }) }}
            </span>
          </span>
          <span v-if="unrealized" class="inline-flex items-baseline gap-2">
            {{ t('account.unrealized') }}
            <strong
              class="font-semibold transition-colors duration-300"
              :class="signTone(unrealized.amount)"
            >
              {{ formatMoney(unrealized.amount, currency, true) }}
            </strong>
            <span :class="signTone(unrealized.amount)">
              {{ formatPercent(unrealized.ratio, { signed: true }) }}
            </span>
          </span>
        </dd>
      </HeroFigure>
      <dl
        class="grid flex-[1_1_260px] grid-cols-[minmax(0,1fr)_auto] gap-x-6 gap-y-2 figures lg:border-l lg:border-hairline lg:pl-7"
      >
        <template v-for="balance in balances" :key="balance.key">
          <dt class="text-muted-foreground">{{ t(`account.balances.${balance.key}`) }}</dt>
          <dd class="text-right font-medium">{{ formatMoney(balance.value, currency) }}</dd>
        </template>
      </dl>
    </div>
    <div v-if="allocation.length" class="flex flex-col gap-2.5">
      <div
        aria-hidden="true"
        class="flex h-2 origin-left animate-grow gap-0.5 overflow-hidden rounded-full"
      >
        <span
          v-for="slice in allocation"
          :key="slice.key"
          class="basis-0 transition-[flex-grow] duration-500"
          :class="slice.color"
          :style="{ flexGrow: slice.share }"
        />
      </div>
      <ul
        :aria-label="t('account.allocation')"
        class="flex flex-wrap gap-x-4.5 gap-y-1.5 figures text-small"
      >
        <li v-for="slice in allocation" :key="slice.key" class="inline-flex items-center gap-1.5">
          <span aria-hidden="true" class="size-2 rounded-xs" :class="slice.color" />
          <span class="font-medium">{{ slice.label }}</span>
          <span class="text-faint">{{ formatPercent(slice.share, { digits: 1 }) }}</span>
        </li>
      </ul>
    </div>
  </Card>
</template>
