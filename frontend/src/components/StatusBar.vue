<script setup lang="ts">
import { computed, ref } from 'vue'
import { useIntervalFn } from '@vueuse/core'

import HoverTip from '@/components/HoverTip.vue'
import SessionLabel from '@/components/SessionLabel.vue'
import StatusDot from '@/components/StatusDot.vue'
import { locale, t } from '@/i18n'
import { noticeText } from '@/lib/notices'
import { useStatus } from '@/queries/status'

/** The market, the Gateway, and running studies, kept in the header on every page. */
const status = useStatus()
const now = ref(new Date())
useIntervalFn(() => {
  now.value = new Date()
  void status.refetch()
}, 30_000)

const current = computed(() => status.data.value)
const changesAt = computed(() => (current.value ? new Date(current.value.market_changes_at) : null))

const left = computed(() => {
  if (!changesAt.value) return ''
  const minutes = Math.max(Math.ceil((changesAt.value.getTime() - now.value.getTime()) / 60_000), 0)
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  return h ? t('pulse.hoursMinutes', { h, m }) : t('pulse.minutes', { m })
})
const opensAt = computed(() =>
  changesAt.value
    ? new Intl.DateTimeFormat(locale.value, {
        weekday: 'short',
        hour: '2-digit',
        minute: '2-digit',
        hourCycle: 'h23',
      }).format(changesAt.value)
    : '',
)
</script>

<template>
  <div
    v-if="current"
    class="flex min-w-0 animate-fade flex-wrap items-center figures text-small whitespace-nowrap lg:gap-0.5"
  >
    <span class="inline-flex min-h-6 flex-wrap items-center gap-x-1.5 px-1.5 lg:min-h-8 lg:px-2.5">
      <SessionLabel :session="current.session" />
      <span class="text-faint">{{ current.session === 'regular' ? left : opensAt }}</span>
    </span>
    <HoverTip
      v-if="current.gateway"
      :text="current.gateway.error && noticeText(current.gateway.error)"
    >
      <RouterLink
        :to="{ name: 'account' }"
        class="inline-flex min-h-6 items-center gap-1.5 rounded-lg px-1.5 transition-colors duration-150 hover:bg-muted lg:min-h-8 lg:px-2.5"
      >
        <StatusDot :tone="current.gateway.error ? 'warning' : 'success'" />
        <span
          class="font-medium transition-colors duration-300"
          :class="!current.gateway.connected && 'text-warning-ink line-through decoration-[1.5px]'"
          >IBKR</span
        >
      </RouterLink>
    </HoverTip>
    <RouterLink
      v-if="current.running_studies"
      :to="{ name: 'research' }"
      :aria-label="t('pulse.researching', { n: current.running_studies }, current.running_studies)"
      class="inline-flex min-h-6 animate-fade items-center gap-2 rounded-lg px-1.5 transition-colors duration-150 hover:bg-muted lg:min-h-8 lg:px-2.5"
    >
      <StatusDot tone="info" live />
      <span class="font-medium">{{ current.running_studies }}</span>
    </RouterLink>
  </div>
</template>
