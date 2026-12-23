<script setup lang="ts">
import type { HistoryTrade, Order } from '@/api/types'
import { t } from '@/i18n'
import { formatMoney, formatShares } from '@/lib/formatters'

type Trade = Pick<HistoryTrade, 'side' | 'quantity' | 'symbol'>

defineProps<{ order: Order | Trade; currency: string }>()

// How the order is priced: at a limit, at the market, or in the opening auction.
const terms = (order: Order, currency: string) =>
  order.order_type === 'limit'
    ? t('orders.limit', { price: formatMoney(order.limit_price, currency) })
    : t(order.order_type === 'moo' ? 'orders.atOpen' : 'orders.atMarket')
</script>

<template>
  <span
    class="font-medium"
    :class="order.side === 'buy' ? 'text-success-ink' : 'text-destructive-ink'"
    >{{ order.side === 'buy' ? t('common.buy') : t('common.sell') }}</span
  >
  {{ formatShares(order.quantity) }}
  <!-- Vue drops a line break between two tags, so the space before the terms is written out. -->
  <span class="font-medium text-foreground">{{ order.symbol }}</span>{{ ' ' }}
  <span v-if="'order_type' in order" class="text-muted-foreground">{{
    terms(order, currency)
  }}</span>
</template>
