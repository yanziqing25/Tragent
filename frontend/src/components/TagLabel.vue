<script setup lang="ts">
import type { Tone } from '@/lib/status'

/** A short word that sorts what it sits beside, on its tone's soft ground. */
withDefaults(defineProps<{ tone?: Tone }>(), { tone: 'neutral' })

const SOFT: Record<Tone, string> = {
  neutral: 'bg-muted text-muted-foreground',
  success: 'bg-success-soft text-success-ink',
  info: 'bg-info-soft text-info-ink',
  warning: 'bg-warning-soft text-warning-ink',
  danger: 'bg-destructive-soft text-destructive-ink',
}
</script>

<template>
  <span
    class="inline-flex h-5 shrink-0 items-center rounded-full px-2 text-2xs font-medium"
    :class="SOFT[tone]"
  >
    <slot />
  </span>
</template>
