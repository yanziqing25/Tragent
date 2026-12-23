<script setup lang="ts">
import { computed, ref } from 'vue'
import { ArrowRight, Rocket } from '@lucide/vue'

import InfoTip from '@/components/InfoTip.vue'
import SegmentedControl from '@/components/SegmentedControl.vue'
import StatusBadge from '@/components/StatusBadge.vue'
import TextLink from '@/components/TextLink.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { CardFooter } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { formatMoney, formatUpdated } from '@/lib/formatters'
import { deploymentStatus } from '@/lib/status'
import { useDeploy, useDeployments, usePaperAccounts } from '@/queries/trading'

/** Deploy the selected result with an amount of capital; a result trades from one deployment. */
const props = defineProps<{
  threadId: string
  name: string
  shorts: boolean
  minute: boolean
}>()

const deploy = useDeploy()
const deployments = useDeployments()
const accounts = usePaperAccounts()
const choices = computed(() =>
  (accounts.data.value ?? [])
    .filter((a) => a.broker === 'ibkr' || (a.broker === 'futu' && !props.minute))
    .map((a) => ({
      value: String(a.id),
      label: t(`brokers.names.${a.broker}`),
      ...a,
    })),
)
const selected = ref('')
const choice = computed(
  () => choices.value.find((a) => a.value === selected.value) ?? choices.value[0],
)
const capital = ref('')
const amount = computed(() => Number(capital.value))
const confirming = ref<(typeof choices.value)[number]>()

const running = computed(() =>
  deployments.data.value?.deployments.find(
    (d) => d.thread_id === props.threadId && d.status !== 'stopped',
  ),
)

const confirm = () => {
  if (!confirming.value) return
  deploy.mutate({
    thread_id: props.threadId,
    capital: amount.value,
    broker_account_id: confirming.value.id,
  })
  confirming.value = undefined
}
</script>

<template>
  <CardFooter>
    <Alert v-if="deploy.error.value" variant="destructive">
      {{ errorMessage(deploy.error.value) }}
    </Alert>
    <div
      v-if="running"
      role="status"
      class="flex animate-fade flex-wrap items-center gap-x-4 gap-y-2"
    >
      <Rocket class="size-4 text-muted-foreground" />
      <StatusBadge :tone="deploymentStatus(running.status).tone">
        {{ deploymentStatus(running.status).label }}
      </StatusBadge>
      <span class="figures"
        >{{ t(`brokers.names.${running.broker}`) }} ·
        {{ formatMoney(running.capital, 'USD') }}</span
      >
      <TextLink tone="brand" as-child>
        <RouterLink :to="{ name: 'strategies' }">
          {{ t('app.nav.strategies') }} <ArrowRight />
        </RouterLink>
      </TextLink>
    </div>
    <div
      v-else-if="confirming"
      role="alertdialog"
      aria-labelledby="deploy-confirm"
      class="flex animate-fade flex-wrap items-center gap-x-4 gap-y-2"
    >
      <Rocket class="size-4 text-muted-foreground" />
      <span id="deploy-confirm" class="font-medium">
        {{ confirming.label }} · {{ confirming.name }} ·
        {{ t('deploy.confirm', { name, capital: formatMoney(amount, 'USD') }) }}
      </span>
      <InfoTip
        v-if="deployments.data.value"
        :label="t('deploy.title')"
        :text="
          confirming.broker === 'futu'
            ? t('brokers.futuRun', { time: formatUpdated(deployments.data.value.futu_run_at) })
            : minute
              ? t('deploy.minuteRun')
              : t('deploy.firstRun', { time: formatUpdated(deployments.data.value.next_run_at) })
        "
      />
      <span class="flex-1" />
      <Button variant="ghost" @click="confirming = undefined">{{ t('common.back') }}</Button>
      <Button @click="confirm">{{ t('deploy.confirmButton') }}</Button>
    </div>
    <form
      v-else
      class="flex flex-wrap items-center gap-2"
      @submit.prevent="amount > 0 && (confirming = choice)"
    >
      <Rocket class="size-4 text-muted-foreground" />
      <span class="mr-1 font-medium">{{ t('deploy.title') }}</span>
      <SegmentedControl
        v-if="choices.length > 1"
        :model-value="choice?.value ?? ''"
        :options="choices"
        :label="t('brokers.broker')"
        @update:model-value="selected = $event"
      />
      <span v-else-if="choice" class="text-muted-foreground">{{ choice.label }}</span>
      <TextLink tone="brand" v-else-if="!accounts.isPending.value" as-child
        ><RouterLink to="/account">{{ t('brokers.link') }}</RouterLink></TextLink
      >
      <Input
        v-model="capital"
        name="capital"
        inputmode="decimal"
        class="h-9 w-45"
        :aria-label="t('deploy.capital')"
        :placeholder="t('deploy.capital')"
      />
      <Button type="submit" :disabled="!choice || !(amount > 0)" :loading="deploy.isLoading.value">
        {{ t('deploy.submit') }}
      </Button>
      <InfoTip
        v-if="shorts && choice?.broker === 'ibkr'"
        :label="t('deploy.title')"
        :text="t('deploy.borrowNote')"
      />
    </form>
  </CardFooter>
</template>
