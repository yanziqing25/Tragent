<script setup lang="ts">
import type { AccountView } from '@/api/types'
import StatusBadge from '@/components/StatusBadge.vue'
import OrderSummary from '@/components/trading/OrderSummary.vue'
import { Card, CardHeader } from '@/components/ui/card'
import {
  Table,
  TableBody,
  TableCell,
  TableEmpty,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { t } from '@/i18n'
import { formatMoney, formatUpdated } from '@/lib/formatters'
import { orderStatus } from '@/lib/status'

/** The orders and trades of the last month at Schwab, which Tragent only reads. */
defineProps<{ activity: NonNullable<AccountView['activity']> }>()
</script>

<template>
  <Card v-for="section in ['orders', 'trades'] as const" :key="section" as="section" pad="flush">
    <CardHeader>
      {{ t(section === 'orders' ? 'orders.title' : 'history.title') }}
      <template #actions>
        <span class="text-small text-muted-foreground">{{ t('brokers.recent') }}</span>
      </template>
    </CardHeader>
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>{{ t('history.time') }}</TableHead>
          <TableHead>{{ t(section === 'orders' ? 'orders.order' : 'history.trade') }}</TableHead>
          <TableHead class="text-right">{{ t('common.price') }}</TableHead>
          <TableHead v-if="section === 'orders'">{{ t('common.status') }}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        <TableRow v-for="(row, index) in activity[section]" :key="index" class="max-lg:grid-cols-3">
          <TableCell
            class="figures whitespace-nowrap text-muted-foreground max-lg:row-start-2 max-lg:text-small"
          >
            {{ formatUpdated(row.time) }}
          </TableCell>
          <TableCell class="whitespace-nowrap max-lg:col-span-2 max-lg:row-start-1">
            <OrderSummary :order="row" currency="USD" />
          </TableCell>
          <!-- An order's status stands where a trade shows its price. -->
          <TableCell
            :data-label="row.status ? t('common.price') : undefined"
            class="text-right figures"
            :class="!row.status && 'max-lg:col-start-3 max-lg:row-start-1'"
          >
            {{ formatMoney(row.price, 'USD') }}
          </TableCell>
          <TableCell
            v-if="row.status"
            class="max-lg:col-start-3 max-lg:row-start-1 max-lg:justify-self-end"
          >
            <StatusBadge :tone="orderStatus(row.status).tone">
              {{ orderStatus(row.status).label }}
            </StatusBadge>
          </TableCell>
        </TableRow>
        <TableEmpty v-if="!activity[section].length" :colspan="section === 'orders' ? 4 : 3">
          {{ t(section === 'orders' ? 'orders.empty' : 'brokers.empty') }}
        </TableEmpty>
      </TableBody>
    </Table>
  </Card>
</template>
