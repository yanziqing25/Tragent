<script setup lang="ts">
import { computed, ref } from 'vue'
import { Pencil } from '@lucide/vue'

import type { DeploymentList } from '@/api/types'
import HeroFigure from '@/components/HeroFigure.vue'
import InfoTip from '@/components/InfoTip.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { formatMoney, formatPercent, formatUpdated, signTone } from '@/lib/formatters'
import { backtestGap } from '@/lib/strategy'
import { useBuyLimit } from '@/queries/trading'

/** What the deployments are worth together, when they run next, and what they may buy in a day. */
const props = defineProps<{ list: DeploymentList }>()

// The running deployments together; one not yet run still holds its capital.
const totals = computed(() => {
  const running = props.list.deployments.filter((d) => d.status !== 'stopped')
  if (!running.length) return null
  const capital = running.reduce((sum, d) => sum + d.capital, 0)
  const equity = running.reduce((sum, d) => sum + (d.equity ?? d.capital), 0)
  const replayed = running.filter((d) => d.equity !== null && d.replay_equity)
  const gap = replayed.length
    ? backtestGap(
        replayed.reduce((sum, d) => sum + d.equity!, 0),
        replayed.reduce((sum, d) => sum + d.replay_equity!, 0),
      )
    : null
  return { equity, pnl: equity - capital, ratio: (equity - capital) / capital, gap }
})

const nextRun = computed(() => {
  const { deployments, next_run_at, futu_run_at } = props.list
  const active = deployments.filter((d) => d.status === 'active')
  if (!active.some((d) => d.broker === 'futu')) return next_run_at
  if (!active.some((d) => d.broker === 'ibkr')) return futu_run_at
  return futu_run_at < next_run_at ? futu_run_at : next_run_at
})

const buyLimit = useBuyLimit()
const editing = ref(false)
const amount = ref('')
const entered = computed(() => Number(amount.value))
const used = computed(() => {
  const { daily_buy_limit, bought_today } = props.list
  return daily_buy_limit ? `${Math.min((bought_today / daily_buy_limit) * 100, 100)}%` : '0%'
})

const edit = () => {
  amount.value = String(props.list.daily_buy_limit ?? '')
  editing.value = true
}

const save = async (limit: number | null) => {
  try {
    await buyLimit.mutateAsync(limit)
  } catch {
    return
  }
  editing.value = false
}
</script>

<template>
  <Card as="section" pad="hero" raised class="flex flex-wrap items-center gap-x-10 gap-y-5 figures">
    <Alert v-if="buyLimit.error.value" variant="destructive">
      {{ errorMessage(buyLimit.error.value) }}
    </Alert>
    <HeroFigure
      v-if="totals"
      :label="t('strategies.deployedEquity')"
      :value="formatMoney(totals.equity, 'USD')"
    >
      <dd class="mt-1.5 flex flex-wrap items-center gap-2">
        <span class="text-small text-muted-foreground">{{ t('strategies.pnl') }}</span>
        <span
          class="text-md font-semibold transition-colors duration-300"
          :class="signTone(totals.pnl)"
        >
          {{ formatMoney(totals.pnl, 'USD', true) }}
        </span>
        <span :class="signTone(totals.pnl)">
          {{ formatPercent(totals.ratio, { signed: true }) }}
        </span>
        <template v-if="totals.gap !== null">
          <span class="ml-2 text-small text-muted-foreground">
            {{ t('strategies.vsBacktest') }}
          </span>
          <span class="text-md font-semibold">
            {{ formatPercent(totals.gap, { signed: true, digits: 1 }) }}
          </span>
        </template>
      </dd>
    </HeroFigure>
    <dl
      class="flex min-w-0 flex-[1_1_300px] flex-col gap-3"
      :class="totals && 'lg:border-l lg:border-hairline lg:pl-7'"
    >
      <div class="flex flex-col gap-0.5">
        <dt class="text-small text-muted-foreground">{{ t('strategies.nextRun') }}</dt>
        <dd class="font-medium">{{ formatUpdated(nextRun) }}</dd>
      </div>
      <div class="flex flex-col gap-1">
        <dt class="inline-flex items-center gap-1 text-small text-muted-foreground">
          {{ t('strategies.buyLimit') }}
          <InfoTip
            :label="t('strategies.buyLimit')"
            :text="
              list.daily_buy_limit === null
                ? t('strategies.buyLimitNone')
                : t('strategies.buyLimitSet', { limit: formatMoney(list.daily_buy_limit, 'USD') })
            "
          />
        </dt>
        <dd>
          <form
            v-if="editing"
            class="flex animate-fade flex-wrap items-center gap-2"
            @submit.prevent="save(entered)"
          >
            <Input
              v-model="amount"
              name="buy-limit"
              inputmode="decimal"
              class="h-9 w-36"
              :aria-label="t('strategies.buyLimit')"
              :placeholder="t('strategies.buyLimitLabel')"
              :disabled="buyLimit.isLoading.value"
            />
            <Button
              type="submit"
              size="sm"
              :disabled="!(entered > 0) || buyLimit.isLoading.value"
              :loading="buyLimit.isLoading.value && buyLimit.variables.value !== null"
            >
              {{ t('strategies.buyLimitSave') }}
            </Button>
            <Button
              type="button"
              size="sm"
              variant="ghost"
              :disabled="buyLimit.isLoading.value"
              :loading="buyLimit.isLoading.value && buyLimit.variables.value === null"
              @click="save(null)"
            >
              {{ t('strategies.buyLimitClear') }}
            </Button>
            <Button
              type="button"
              size="sm"
              variant="ghost"
              :disabled="buyLimit.isLoading.value"
              @click="editing = false"
            >
              {{ t('common.cancel') }}
            </Button>
          </form>
          <div v-else class="flex items-center gap-2.5">
            <template v-if="list.daily_buy_limit !== null">
              <span class="font-medium whitespace-nowrap">
                {{ formatMoney(list.bought_today, 'USD') }}
                <span class="font-normal text-faint">
                  / {{ formatMoney(list.daily_buy_limit, 'USD') }}
                </span>
              </span>
              <span aria-hidden="true" class="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                <span
                  class="block h-full origin-left animate-grow rounded-full bg-brand transition-[width] duration-500"
                  :style="{ width: used }"
                />
              </span>
            </template>
            <span v-else class="flex-1 font-medium">{{ t('strategies.buyLimitClear') }}</span>
            <Button
              variant="ghost"
              size="icon-sm"
              :aria-label="t('strategies.buyLimitEdit')"
              @click="edit"
            >
              <Pencil />
            </Button>
          </div>
        </dd>
      </div>
    </dl>
  </Card>
</template>
