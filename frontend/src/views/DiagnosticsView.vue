<script setup lang="ts">
import { RotateCw } from '@lucide/vue'

import PageFrame from '@/components/PageFrame.vue'
import StatusBadge from '@/components/StatusBadge.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { formatNumber } from '@/lib/formatters'
import { useDiagnostics } from '@/queries/status'

// Opening the page runs the checks; the model and embedding checks make one real request each.
const checks = useDiagnostics()
checks.mutate()
</script>

<template>
  <PageFrame :title="t('diagnostics.title')">
    <template #actions>
      <Button variant="outline" @click="checks.mutate()" :loading="checks.isLoading.value">
        <RotateCw />
        {{ checks.isLoading.value ? t('diagnostics.checking') : t('diagnostics.run') }}
      </Button>
    </template>

    <Alert v-if="checks.error.value" variant="destructive">
      {{ errorMessage(checks.error.value) }}
    </Alert>

    <Card
      as="ul"
      pad="flush"
      v-if="checks.data.value"
      :class="checks.isLoading.value && 'opacity-50'"
      class="animate-rise transition-opacity duration-200 [animation-delay:60ms]"
    >
      <li
        v-for="(check, index) in checks.data.value"
        :key="check.name"
        class="grid animate-rise grid-cols-[minmax(0,1fr)_auto_auto] items-center gap-x-3 gap-y-1.5 border-b border-hairline px-4 py-3.5 transition-colors duration-150 last:border-0 hover:bg-surface lg:grid-cols-[140px_72px_minmax(0,1fr)_64px] lg:gap-4 lg:px-5"
        :style="{ animationDelay: `${80 + index * 60}ms` }"
      >
        <span class="font-medium">{{ check.name }}</span>
        <StatusBadge :tone="check.ok ? 'success' : 'danger'">
          {{ check.ok ? t('diagnostics.pass') : t('diagnostics.fail') }}
        </StatusBadge>
        <span
          class="order-last col-span-full min-w-0 break-words lg:order-none lg:col-span-1"
          :class="check.ok ? 'text-muted-foreground' : 'text-destructive-ink'"
        >
          {{ check.detail }}
        </span>
        <span class="text-right figures text-small whitespace-nowrap text-faint">
          {{ t('diagnostics.seconds', { value: formatNumber(check.duration) }) }}
        </span>
      </li>
    </Card>
    <Card
      as="ul"
      pad="flush"
      v-else-if="checks.isLoading.value"
      aria-busy="true"
      class="animate-fade"
    >
      <li
        v-for="row in 5"
        :key="row"
        class="grid grid-cols-[minmax(0,1fr)_auto_auto] items-center gap-x-3 gap-y-2 border-b border-hairline px-4 py-4 last:border-0 lg:grid-cols-[140px_72px_minmax(0,1fr)_64px] lg:gap-4 lg:px-5"
      >
        <Skeleton class="h-3.5 w-24" />
        <Skeleton class="h-3.5 w-12" />
        <Skeleton class="order-last col-span-full h-3.5 w-3/4 lg:order-none lg:col-span-1" />
        <Skeleton class="ml-auto h-3.5 w-10" />
      </li>
    </Card>
  </PageFrame>
</template>
