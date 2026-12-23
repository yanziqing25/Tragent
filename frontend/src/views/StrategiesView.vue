<script setup lang="ts">
import { computed, ref } from 'vue'
import { Pause } from '@lucide/vue'

import PageFrame from '@/components/PageFrame.vue'
import DeploymentsSummary from '@/components/trading/DeploymentsSummary.vue'
import DeploymentsTable from '@/components/trading/DeploymentsTable.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { EmptyState } from '@/components/ui/empty'
import { Skeleton } from '@/components/ui/skeleton'
import { t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { useDeployments, usePauseAll, useTradingFeed } from '@/queries/trading'

const deployments = useDeployments()
const pauseAll = usePauseAll()
useTradingFeed()

const list = computed(() => deployments.data.value)
const active = computed(
  () => list.value?.deployments.filter((d) => d.status === 'active').length ?? 0,
)
const error = computed(() => deployments.error.value ?? pauseAll.error.value)

const confirming = ref(false)
const confirmPauseAll = async () => {
  await pauseAll.mutateAsync().catch(() => {})
  confirming.value = false
}
</script>

<template>
  <PageFrame :title="t('strategies.title')">
    <template #actions>
      <Button v-if="active && !confirming" variant="danger-outline" @click="confirming = true">
        <Pause />
        {{ t('strategies.pauseAll') }}
      </Button>
    </template>

    <div
      v-if="confirming && list"
      role="alertdialog"
      aria-labelledby="pause-all-title"
      class="flex animate-fade flex-wrap items-center justify-between gap-x-6 gap-y-3 rounded-xl border border-destructive/30 bg-destructive-soft px-4 py-3.5 text-destructive-ink"
    >
      <div class="flex flex-col gap-0.5">
        <span id="pause-all-title" class="font-semibold">{{ t('strategies.pauseAllTitle') }}</span>
        <span class="figures text-small">
          {{ t('strategies.pauseAllCounts', { n: active, orders: list.working_orders }) }}
        </span>
        <span class="text-small">{{ t('strategies.pauseAllHint') }}</span>
      </div>
      <div class="flex flex-wrap justify-end gap-2">
        <Button variant="ghost" :disabled="pauseAll.isLoading.value" @click="confirming = false">
          {{ t('common.cancel') }}
        </Button>
        <Button
          variant="destructive"
          class="h-auto max-w-full py-2 whitespace-normal"
          :loading="pauseAll.isLoading.value"
          @click="confirmPauseAll"
        >
          {{ t('strategies.pauseAllConfirm') }}
        </Button>
      </div>
    </div>

    <Alert v-if="error" variant="destructive">{{ errorMessage(error) }}</Alert>

    <template v-if="list">
      <DeploymentsSummary :list="list" class="animate-rise [animation-delay:60ms]" />
      <DeploymentsTable v-if="list.deployments.length" :deployments="list.deployments" />
      <Card v-else pad="flush" class="animate-rise [animation-delay:80ms]">
        <EmptyState>{{ t('strategies.empty') }}</EmptyState>
      </Card>
    </template>
    <div
      v-else-if="deployments.isPending.value"
      aria-busy="true"
      class="flex animate-fade flex-col gap-6"
    >
      <Card pad="hero" raised class="flex flex-wrap items-center gap-x-10 gap-y-5">
        <div class="flex flex-[999_1_420px] flex-col gap-2.5">
          <Skeleton class="h-3.5 w-28" />
          <Skeleton class="h-10 w-full max-w-70 rounded-lg sm:h-11" />
          <Skeleton class="h-4.5 w-65" />
        </div>
        <div class="flex flex-[1_1_300px] flex-col gap-3.5 lg:border-l lg:border-hairline lg:pl-7">
          <Skeleton class="h-3.5 w-16" />
          <Skeleton class="h-4 w-32" />
          <Skeleton class="h-3.5 w-24" />
          <Skeleton class="h-4" />
        </div>
      </Card>
      <DeploymentsTable />
    </div>
  </PageFrame>
</template>
