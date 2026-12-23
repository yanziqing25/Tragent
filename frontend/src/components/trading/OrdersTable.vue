<script setup lang="ts">
import { computed, ref, shallowRef } from 'vue'

import type { AccountView, Order } from '@/api/types'
import StatusBadge from '@/components/StatusBadge.vue'
import CancelOrderDialog from '@/components/trading/CancelOrderDialog.vue'
import OrderSummary from '@/components/trading/OrderSummary.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardHeader } from '@/components/ui/card'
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
import { errorMessage } from '@/lib/errors'
import { formatMoney, formatShares, formatUpdated } from '@/lib/formatters'
import { noticeText } from '@/lib/notices'
import { isOpenOrder, orderStatus } from '@/lib/status'
import { useCancelOrder, useOrders } from '@/queries/trading'

const props = defineProps<{ account: AccountView; currency: string }>()

const orders = useOrders(props.account)
const cancel = useCancelOrder()

// Open orders stay on top, where they can be cancelled, however many newer ones have finished.
const listed = computed(() =>
  [...(orders.data.value ?? [])].sort(
    (a, b) => Number(isOpenOrder(b)) - Number(isOpenOrder(a)) || b.id - a.id,
  ),
)

// Each order as it stood when its cancel was asked for; the broker's answer arrives as a newer copy.
const cancelling = shallowRef(new Map<number, Order>())

const forget = (orderId: number) => {
  const next = new Map(cancelling.value)
  next.delete(orderId)
  cancelling.value = next
}

const confirming = ref(false)
const confirmed = shallowRef<Order>()

const askCancel = (order: Order) => {
  confirmed.value = order
  confirming.value = true
}

const requestCancel = (order: Order) => {
  // The order may have changed while the dialog was open.
  const current = orders.data.value?.find((known) => known.id === order.id) ?? order
  cancelling.value = new Map(cancelling.value).set(order.id, current)
  cancel.mutateAsync(order.id).catch(() => forget(order.id))
}

// Waiting lasts until the order finishes or the broker answers that the Gateway is away.
const isCancelling = (order: Order) => {
  const asked = cancelling.value.get(order.id)
  return asked !== undefined && isOpenOrder(order) && !(order !== asked && order.error !== null)
}

const fill = (order: Order) =>
  `${formatShares(order.filled_quantity)} / ${formatShares(order.quantity)}`
</script>

<template>
  <Card as="section" pad="flush">
    <CardHeader>{{ t('orders.title') }}</CardHeader>
    <Alert
      v-if="orders.error.value || cancel.error.value"
      variant="destructive"
      class="mx-4 mb-3 w-auto"
    >
      {{ errorMessage(orders.error.value ?? cancel.error.value) }}
    </Alert>
    <Table :more="orders.more.value" :load="orders.load">
      <TableHeader>
        <TableRow>
          <TableHead>{{ t('orders.placed') }}</TableHead>
          <TableHead>{{ t('orders.order') }}</TableHead>
          <TableHead class="text-right">{{ t('orders.filled') }}</TableHead>
          <TableHead class="text-right">{{ t('orders.avgPrice') }}</TableHead>
          <TableHead>{{ t('common.status') }}</TableHead>
          <TableHead class="text-right">
            <span class="sr-only">{{ t('orders.cancel') }}</span>
          </TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        <TableRow v-for="order in listed" :key="order.id" class="max-lg:grid-cols-3">
          <TableCell
            class="figures whitespace-nowrap text-muted-foreground max-lg:row-start-2 max-lg:text-small"
          >
            {{ formatUpdated(order.created_at) }}
          </TableCell>
          <TableCell class="whitespace-nowrap max-lg:col-span-2 max-lg:row-start-1">
            <OrderSummary :order="order" :currency="currency" />
            <StatusBadge v-if="order.deployment_id !== null" tone="neutral" class="ml-1.5">
              {{ t('orders.strategy') }}
            </StatusBadge>
          </TableCell>
          <TableCell :data-label="t('orders.filled')" class="text-right figures">
            {{ fill(order) }}
          </TableCell>
          <TableCell :data-label="t('orders.avgPrice')" class="text-right figures">
            {{ formatMoney(order.avg_fill_price, currency) }}
          </TableCell>
          <TableCell class="max-lg:col-start-3 max-lg:row-start-1 max-lg:justify-self-end">
            <div class="flex flex-col gap-0.5 max-lg:items-end">
              <StatusBadge :tone="orderStatus(order.status).tone">
                {{ orderStatus(order.status).label }}
              </StatusBadge>
              <span v-if="order.error" class="max-w-60 text-xs text-muted-foreground">
                {{ noticeText(order.error) }}
              </span>
            </div>
          </TableCell>
          <TableCell
            class="text-right max-lg:col-span-3"
            :class="!isOpenOrder(order) && 'max-lg:hidden'"
          >
            <Button
              v-if="isOpenOrder(order)"
              variant="ghost"
              size="sm"
              @click="askCancel(order)"
              :loading="isCancelling(order)"
            >
              {{ isCancelling(order) ? t('orders.cancelling') : t('orders.cancel') }}
            </Button>
          </TableCell>
        </TableRow>
        <TableSkeleton v-if="orders.isPending.value" :columns="6" />
        <TableEmpty v-else-if="!orders.data.value?.length" :colspan="6">
          {{ t('orders.empty') }}
        </TableEmpty>
      </TableBody>
    </Table>
    <CancelOrderDialog
      v-model:open="confirming"
      :order="confirmed"
      :currency="currency"
      @confirm="requestCancel"
    />
  </Card>
</template>
