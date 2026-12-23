<script setup lang="ts">
import type { USSession } from '@/api/types'
import StatusDot from '@/components/StatusDot.vue'
import { t } from '@/i18n'
import type { Tone } from '@/lib/status'

/** The US stock session now: the regular one, an extended one, or none. */
defineProps<{ session: USSession }>()

const TONE: Record<USSession, Tone> = {
  regular: 'success',
  pre_market: 'info',
  after_hours: 'info',
  overnight: 'info',
  closed: 'neutral',
}
</script>

<template>
  <span class="inline-flex items-center gap-1.5 font-medium">
    <StatusDot :tone="TONE[session]" />
    {{ t(`session.${session}`) }}
  </span>
</template>
