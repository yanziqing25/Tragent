<script setup lang="ts">
import { computed, ref } from 'vue'

import type { BrokerName, OrderRequest } from '@/api/types'
import SegmentedControl from '@/components/SegmentedControl.vue'
import SessionLabel from '@/components/SessionLabel.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardTitle } from '@/components/ui/card'
import { Field } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { useStatus } from '@/queries/status'
import { usePlaceOrder } from '@/queries/trading'

const props = defineProps<{ accountId: number; broker: BrokerName }>()
const place = usePlaceOrder()
const status = useStatus()
const session = computed(() => status.data.value?.session)
const closed = computed(() => props.broker === 'futu' && session.value !== 'regular')
const symbol = ref('')
const side = ref<OrderRequest['side']>('buy')
const orderType = ref<OrderRequest['order_type']>('market')
const quantity = ref('')
const limitPrice = ref('')
// One key per order: a retry after a lost response reuses it, so the server makes one order.
const clientOrderId = ref(crypto.randomUUID())

const shares = computed(() => Number(quantity.value))
const price = computed(() => Number(limitPrice.value))
const ready = computed(
  () =>
    !closed.value &&
    symbol.value.trim() !== '' &&
    Number.isInteger(shares.value) &&
    shares.value > 0 &&
    (orderType.value === 'market' || price.value > 0),
)

const sides = computed(
  () =>
    [
      { value: 'buy', label: t('common.buy'), tone: 'success' },
      { value: 'sell', label: t('common.sell'), tone: 'danger' },
    ] as const,
)
const orderTypes = computed(
  () =>
    [
      { value: 'market', label: t('ticket.market') },
      { value: 'limit', label: t('ticket.limit') },
    ] as const,
)

// IBKR takes market orders only in the regular session, and holds others until it opens.
const action = computed(() => {
  const atOpen =
    props.broker === 'ibkr' &&
    orderType.value === 'market' &&
    session.value &&
    session.value !== 'regular'
  if (side.value === 'buy') return atOpen ? 'ticket.buyAtOpen' : 'ticket.buy'
  return atOpen ? 'ticket.sellAtOpen' : 'ticket.sell'
})

const submit = async () => {
  try {
    await place.mutateAsync({
      client_order_id: clientOrderId.value,
      broker_account_id: props.accountId,
      symbol: symbol.value.trim(),
      side: side.value,
      order_type: orderType.value,
      quantity: shares.value,
      limit_price: orderType.value === 'limit' ? price.value : null,
    })
  } catch {
    return
  }
  clientOrderId.value = crypto.randomUUID()
  quantity.value = ''
  limitPrice.value = ''
}
</script>

<template>
  <Card as="form" @submit.prevent="submit" class="flex flex-col gap-3.5">
    <div class="flex items-center justify-between gap-2">
      <CardTitle>{{ t('ticket.title') }}</CardTitle>
      <SessionLabel v-if="session" :session="session" class="text-small" />
    </div>
    <Alert v-if="place.error.value" variant="destructive">
      {{ errorMessage(place.error.value) }}
    </Alert>
    <div class="grid grid-cols-2 gap-2">
      <SegmentedControl v-model="side" :options="sides" :label="t('ticket.side')" block />
      <SegmentedControl
        v-model="orderType"
        :options="orderTypes"
        :label="t('ticket.orderType')"
        block
      />
    </div>
    <Field :label="t('common.symbol')">
      <Input
        v-model="symbol"
        name="symbol"
        autocomplete="off"
        placeholder="AAPL"
        class="uppercase"
      />
    </Field>
    <div class="grid grid-cols-2 gap-3">
      <Field :label="t('ticket.shares')">
        <Input v-model="quantity" name="quantity" inputmode="numeric" placeholder="10" />
      </Field>
      <Field :label="t('ticket.limitPrice')" :muted="orderType === 'market'">
        <Input
          v-model="limitPrice"
          name="limit-price"
          inputmode="decimal"
          :placeholder="orderType === 'market' ? t('ticket.atMarket') : '150.00'"
          :disabled="orderType === 'market'"
        />
      </Field>
    </div>
    <p v-if="closed && session" class="text-small text-muted-foreground">
      {{ t('notices.futu_hours') }}
    </p>
    <Button type="submit" :disabled="!ready" :loading="place.isLoading.value">
      {{
        t(action, {
          symbol: symbol.trim().toUpperCase() || t('ticket.sharesPlaceholder'),
        })
      }}
    </Button>
  </Card>
</template>
