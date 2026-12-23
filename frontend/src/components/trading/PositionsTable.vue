<script setup lang="ts">
import type { AccountView } from '@/api/types'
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
import { formatMoney, formatShares, signTone } from '@/lib/formatters'

/** What an account holds; undefined while the account loads. */
defineProps<{ positions?: AccountView['positions']; currency: string }>()
</script>

<template>
  <Card as="section" pad="flush">
    <CardHeader>{{ t('account.positions') }}</CardHeader>
    <Table class="border-t border-hairline">
      <TableHeader>
        <TableRow>
          <TableHead>{{ t('common.symbol') }}</TableHead>
          <TableHead class="text-right">{{ t('common.quantity') }}</TableHead>
          <TableHead class="text-right">{{ t('account.averageCost') }}</TableHead>
          <TableHead class="text-right">{{ t('common.price') }}</TableHead>
          <TableHead class="text-right">{{ t('account.marketValue') }}</TableHead>
          <TableHead class="text-right">{{ t('account.unrealized') }}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        <TableRow
          v-for="position in positions"
          :key="position.symbol"
          class="max-lg:grid-cols-[auto_minmax(0,1fr)_auto] max-lg:items-baseline"
        >
          <TableCell class="font-medium max-lg:font-semibold">{{ position.symbol }}</TableCell>
          <TableCell :data-label="t('common.quantity')" class="text-right figures">
            {{ formatShares(position.quantity) }}
          </TableCell>
          <TableCell :data-label="t('account.averageCost')" class="text-right figures">
            {{ formatMoney(position.average_cost, currency) }}
          </TableCell>
          <TableCell :data-label="t('common.price')" class="text-right figures">
            {{ formatMoney(position.market_price, currency) }}
          </TableCell>
          <TableCell
            class="text-right figures max-lg:col-start-2 max-lg:row-start-1 max-lg:text-left max-lg:text-muted-foreground"
          >
            {{ formatMoney(position.market_value, currency) }}
          </TableCell>
          <TableCell
            class="text-right figures transition-colors duration-300 max-lg:col-start-3 max-lg:row-start-1 max-lg:font-semibold"
            :class="signTone(position.unrealized_pnl)"
          >
            {{ formatMoney(position.unrealized_pnl, currency, true) }}
          </TableCell>
        </TableRow>
        <TableSkeleton v-if="!positions" :columns="6" />
        <TableEmpty v-else-if="!positions.length" :colspan="6">
          {{ t('account.noPositions') }}
        </TableEmpty>
      </TableBody>
    </Table>
  </Card>
</template>
