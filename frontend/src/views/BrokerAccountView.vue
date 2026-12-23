<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { useRoute } from 'vue-router'
import { Clock } from '@lucide/vue'

import { ApiError } from '@/api/client'
import type { BrokerName } from '@/api/types'
import PageFrame from '@/components/PageFrame.vue'
import SegmentedControl from '@/components/SegmentedControl.vue'
import AccountSummary from '@/components/trading/AccountSummary.vue'
import IbkrLogin from '@/components/trading/IbkrLogin.vue'
import LinkBroker from '@/components/trading/LinkBroker.vue'
import OrderTicket from '@/components/trading/OrderTicket.vue'
import OrdersTable from '@/components/trading/OrdersTable.vue'
import PositionsTable from '@/components/trading/PositionsTable.vue'
import SchwabActivity from '@/components/trading/SchwabActivity.vue'
import TradeHistory from '@/components/trading/TradeHistory.vue'
import UnlinkDialog from '@/components/trading/UnlinkDialog.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { t } from '@/i18n'
import { endsSoon } from '@/lib/authorization'
import { errorMessage } from '@/lib/errors'
import { formatUpdated } from '@/lib/formatters'
import {
  useAuthorize,
  useBrokerAccount,
  useReconnectAccount,
  useTradingFeed,
  useUnlinkAccount,
  type AuthorizedBroker,
} from '@/queries/trading'

const LOGIN_REFUSED = 'ibkr_credentials_rejected'

// A broker's authorization sends the user back here with a state that names the broker.
const returnedFrom = String(useRoute().query.state ?? '').split('.')[0]
const choosing = ref(returnedFrom === 'futu' || returnedFrom === 'schwab')
const broker = ref<BrokerName>(choosing.value ? (returnedFrom as BrokerName) : 'ibkr')
const brokers = computed(() =>
  (['ibkr', 'futu', 'schwab'] as const).map((value) => ({
    value,
    label: t(`brokers.names.${value}`),
  })),
)
const account = useBrokerAccount(broker)
const unlink = useUnlinkAccount()
const reconnect = useReconnectAccount()
const reauthorize = useAuthorize()
useTradingFeed()
const editing = ref(false)
const confirmingUnlink = ref(false)

watch(broker, () => {
  editing.value = confirmingUnlink.value = choosing.value = false
  unlink.reset()
  reconnect.reset()
  reauthorize.reset()
})

// Null for a broker with no account linked, and until the account loads.
const linked = computed(() => account.data.value ?? null)
const connection = computed(() => linked.value?.connection)
const expired = computed(() => {
  const error = connection.value?.error
  return error?.code === `${broker.value}_authorize` ? error : null
})
const needsLink = computed(
  () => choosing.value || account.data.value === null || expired.value !== null,
)
const reconnectError = computed(() =>
  connection.value?.connected && !connection.value.error ? null : reconnect.error.value,
)
const loginRefused = computed(
  () =>
    connection.value?.error?.code === LOGIN_REFUSED ||
    (reconnectError.value instanceof ApiError && reconnectError.value.code === LOGIN_REFUSED),
)
// Authorizing again before the authorization ends keeps deployments trading.
const remind = computed(() => endsSoon(linked.value?.authorized_until) && !needsLink.value)
const pageError = computed(
  () =>
    account.error.value ?? unlink.error.value ?? reconnectError.value ?? reauthorize.error.value,
)
const currency = computed(() => linked.value?.balances?.currency ?? 'USD')

const saved = () => {
  editing.value = false
  reconnect.reset()
}

const confirmUnlink = async () => {
  try {
    await unlink.mutateAsync(broker.value)
    editing.value = false
  } catch {
    // The page shows why.
  }
  confirmingUnlink.value = false
}
</script>

<template>
  <PageFrame :title="t('account.title')">
    <template #actions>
      <SegmentedControl
        v-model="broker"
        class="max-sm:order-last max-sm:basis-full max-sm:[&>button]:flex-1"
        :options="brokers"
        :label="t('brokers.broker')"
      />
      <Button v-if="broker !== 'ibkr' && linked" variant="outline" @click="confirmingUnlink = true">
        {{ t('account.unlink') }}
      </Button>
      <Button
        v-if="broker === 'ibkr' && linked && !editing"
        :variant="loginRefused ? 'default' : 'outline'"
        :disabled="reconnect.isLoading.value"
        @click="editing = true"
      >
        {{ t('account.changeLogin') }}
      </Button>
    </template>

    <Alert v-if="pageError" variant="destructive">{{ errorMessage(pageError) }}</Alert>
    <Alert v-if="remind" variant="warning" class="items-center py-2.5 pr-3">
      <template #icon><Clock class="translate-y-0!" /></template>
      {{
        t('brokers.endsSoon', {
          broker: t(`brokers.names.${broker}`),
          time: formatUpdated(linked!.authorized_until!),
        })
      }}
      <template #action>
        <Button
          variant="outline"
          size="sm"
          :loading="reauthorize.isLoading.value"
          @click="reauthorize.mutate(broker as AuthorizedBroker)"
        >
          {{ t('brokers.reauthorize') }}
        </Button>
      </template>
    </Alert>

    <LinkBroker
      v-if="broker !== 'ibkr' && needsLink"
      :key="broker"
      :broker="broker"
      :expired="expired"
      @linked="choosing = false"
    />
    <IbkrLogin
      v-if="broker === 'ibkr' && (account.data.value === null || editing)"
      :linked-username="linked?.username ?? null"
      @saved="saved"
      @cancel="editing = false"
      @unlink="confirmingUnlink = true"
    />

    <template v-if="linked && !editing && !needsLink">
      <AccountSummary
        :account="linked"
        :currency="currency"
        :reconnecting="reconnect.isLoading.value"
        :refreshing="account.isLoading.value"
        :login-refused="loginRefused"
        class="animate-rise [animation-delay:60ms]"
        @reconnect="reconnect.mutate()"
        @refresh="account.refetch()"
      />
      <div
        class="grid animate-rise grid-cols-[minmax(0,1fr)] items-start gap-6 [animation-delay:120ms]"
        :class="broker !== 'schwab' && 'lg:grid-cols-[20rem_minmax(0,1fr)]'"
      >
        <OrderTicket
          v-if="broker !== 'schwab'"
          :key="linked.broker_account_id"
          :account-id="linked.broker_account_id"
          :broker="broker"
        />
        <PositionsTable :positions="linked.positions" :currency="currency" />
      </div>
      <SchwabActivity v-if="linked.activity" :activity="linked.activity" />
      <template v-if="broker !== 'schwab'">
        <OrdersTable
          :key="`orders-${linked.broker_account_id}`"
          :account="linked"
          :currency="currency"
          class="animate-rise [animation-delay:180ms]"
        />
        <TradeHistory
          :key="`history-${linked.broker_account_id}`"
          :account="linked"
          :currency="currency"
          class="animate-rise [animation-delay:240ms]"
        />
      </template>
    </template>
    <div
      v-else-if="account.isPending.value"
      aria-busy="true"
      class="flex animate-fade flex-col gap-6"
    >
      <Card pad="hero" raised class="flex flex-col gap-6">
        <div class="flex items-center gap-3">
          <Skeleton class="h-6 w-23 rounded-full" />
          <Skeleton class="h-3.5 w-24" />
          <Skeleton class="h-3.5 w-35" />
        </div>
        <div class="flex flex-wrap items-end gap-x-10 gap-y-5">
          <div class="flex flex-[999_1_420px] flex-col gap-2.5">
            <Skeleton class="h-3.5 w-24" />
            <Skeleton class="h-10 w-full max-w-75 rounded-lg sm:h-11" />
            <Skeleton class="h-4.5 w-55" />
          </div>
          <div
            class="flex flex-[1_1_260px] flex-col gap-3.5 lg:border-l lg:border-hairline lg:pl-7"
          >
            <div v-for="row in 3" :key="row" class="flex justify-between">
              <Skeleton class="h-3.5 w-24" />
              <Skeleton class="h-3.5 w-24" />
            </div>
          </div>
        </div>
        <Skeleton class="h-2 rounded-full" />
      </Card>
      <div
        class="grid grid-cols-[minmax(0,1fr)] items-start gap-6 lg:grid-cols-[20rem_minmax(0,1fr)]"
      >
        <Card class="flex flex-col gap-4">
          <Skeleton class="h-4.5 w-24" />
          <Skeleton v-for="field in 4" :key="field" class="h-9 rounded-lg" />
        </Card>
        <PositionsTable currency="USD" />
      </div>
    </div>

    <UnlinkDialog
      v-if="linked"
      v-model:open="confirmingUnlink"
      :broker="broker"
      :username="linked.username"
      :connected="linked.connection.connected"
      :pending="unlink.isLoading.value"
      @confirm="confirmUnlink"
    />
  </PageFrame>
</template>
