<script setup lang="ts">
import { computed, ref } from 'vue'
import { Download, RefreshCw, Upload } from '@lucide/vue'

import type { AccountView, HistoryTrade, Statement } from '@/api/types'
import ChipButton from '@/components/ChipButton.vue'
import HoverTip from '@/components/HoverTip.vue'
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
import { formatMoney, formatUpdated, signTone } from '@/lib/formatters'
import {
  useDownloadStatement,
  useExportHistory,
  useStatements,
  useSyncHistory,
  useTradeHistory,
  useUploadStatement,
} from '@/queries/trading'

const props = defineProps<{ account: AccountView; currency: string }>()

const trades = useTradeHistory(props.account)
const statements = useStatements(props.account)
const sync = useSyncHistory()
const upload = useUploadStatement()
const exporting = useExportHistory(props.account.broker)
const download = useDownloadStatement()
const picker = ref<HTMLInputElement | null>(null)

const SOURCES = {
  platform: 'history.platform',
  ibkr: 'history.ibkr',
  statement: 'history.statementSource',
} as const

const tradeKey = (trade: HistoryTrade) =>
  [trade.source, trade.traded_at, trade.symbol, trade.quantity, trade.price].join(' ')

// The trades the latest sync brought in, which stand out for a moment.
const synced = ref(new Set<string>())

const startSync = async () => {
  const known = new Set(trades.data.value?.map(tradeKey))
  upload.reset()
  const result = await sync.mutateAsync().catch(() => undefined)
  const added = result?.added ? (trades.data.value ?? []) : []
  synced.value = new Set(
    added
      .filter((trade) => trade.source === 'ibkr')
      .map(tradeKey)
      .filter((key) => !known.has(key)),
  )
}

const failure = computed(
  () =>
    sync.error.value ??
    upload.error.value ??
    exporting.error.value ??
    download.error.value ??
    trades.error.value,
)
// What the latest sync or import brought in; starting one clears the other's.
const outcome = computed(() => {
  if (sync.data.value) {
    const { added } = sync.data.value
    return added ? t('history.synced', { n: added }) : t('history.syncedNone')
  }
  if (upload.data.value) {
    const { imported, skipped, filename } = upload.data.value
    const key = skipped ? 'history.importedSkipped' : 'history.imported'
    return t(key, { n: imported, file: filename, skipped })
  }
  return null
})

const statementLabel = (statement: Statement) =>
  t('history.statement', { file: statement.filename, n: statement.imported })

const pick = (event: Event) => {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (file) {
    sync.reset()
    upload.mutate(file)
  }
  input.value = ''
}
</script>

<template>
  <Card as="section" pad="flush" class="flex flex-col">
    <CardHeader>
      {{ t('history.title') }}
      <template #actions>
        <HoverTip
          v-for="statement in statements.data.value ?? []"
          :key="statement.id"
          :text="statementLabel(statement)"
        >
          <ChipButton @click="download.mutate(statement.id)">
            <Download />
            <span class="truncate">{{ statementLabel(statement) }}</span>
          </ChipButton>
        </HoverTip>
        <div class="flex flex-wrap gap-2">
          <template v-if="account.broker === 'ibkr'">
            <input ref="picker" type="file" accept=".csv,text/csv" class="hidden" @change="pick" />
            <Button variant="outline" size="sm" :loading="sync.isLoading.value" @click="startSync">
              <RefreshCw />
              {{ t('history.sync') }}
            </Button>
            <Button
              variant="outline"
              size="sm"
              @click="picker?.click()"
              :loading="upload.isLoading.value"
            >
              <Upload />
              {{ t('history.import') }}
            </Button>
          </template>
          <Button
            variant="outline"
            size="sm"
            :loading="exporting.isLoading.value"
            @click="exporting.mutate()"
          >
            <Download />
            {{ t('history.export') }}
          </Button>
        </div>
      </template>
    </CardHeader>

    <Alert v-if="failure" variant="destructive" class="mx-4 mb-3 w-auto">
      {{ errorMessage(failure) }}
    </Alert>
    <p v-if="outcome" role="status" class="animate-fade px-4 pb-3 text-small text-success-ink">
      {{ outcome }}
    </p>

    <Table :more="trades.more.value" :load="trades.load">
      <TableHeader>
        <TableRow>
          <TableHead>{{ t('history.time') }}</TableHead>
          <TableHead>{{ t('history.trade') }}</TableHead>
          <TableHead class="text-right">{{ t('common.price') }}</TableHead>
          <TableHead class="text-right">{{ t('history.commission') }}</TableHead>
          <TableHead class="text-right">{{ t('report.ledger.realized') }}</TableHead>
          <TableHead>{{ t('history.source') }}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        <TableRow
          v-for="trade in trades.data.value ?? []"
          :key="tradeKey(trade)"
          class="max-lg:grid-cols-3"
          :class="synced.has(tradeKey(trade)) && 'animate-flash'"
        >
          <TableCell
            class="figures whitespace-nowrap text-muted-foreground max-lg:row-start-2 max-lg:text-small"
          >
            {{ formatUpdated(trade.traded_at) }}
          </TableCell>
          <TableCell class="whitespace-nowrap max-lg:col-span-2 max-lg:row-start-1">
            <OrderSummary :order="trade" :currency="currency" />
          </TableCell>
          <TableCell class="text-right figures max-lg:col-start-3 max-lg:row-start-1">
            {{ formatMoney(trade.price, currency) }}
          </TableCell>
          <TableCell :data-label="t('history.commission')" class="text-right figures">
            {{ formatMoney(trade.commission, currency) }}
          </TableCell>
          <TableCell
            :data-label="t('report.ledger.realized')"
            class="text-right figures max-lg:order-last max-lg:col-span-3"
            :class="
              trade.realized === null
                ? 'text-faint max-lg:hidden'
                : ['font-medium', signTone(trade.realized)]
            "
          >
            {{ formatMoney(trade.realized, currency, true) }}
          </TableCell>
          <TableCell :data-label="t('history.source')" class="text-muted-foreground">
            {{ t(SOURCES[trade.source]) }}
          </TableCell>
        </TableRow>
        <TableSkeleton v-if="trades.isPending.value" :columns="6" :wide="2" />
        <TableEmpty v-else-if="!trades.data.value?.length" :colspan="6">
          {{ t(account.broker === 'ibkr' ? 'history.empty' : 'brokers.empty') }}
        </TableEmpty>
      </TableBody>
    </Table>
  </Card>
</template>
