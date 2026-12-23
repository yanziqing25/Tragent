<script setup lang="ts">
import StatusDot from '@/components/StatusDot.vue'
import type { Tone } from '@/lib/status'

/** A state as a dot and its words in the state's ink; a live state's dot sends out a ring. */
withDefaults(defineProps<{ tone: Tone; pulse?: boolean; size?: 'sm' | 'md' }>(), {
  size: 'sm',
})

const INK: Record<Tone, string> = {
  neutral: 'text-muted-foreground',
  success: 'text-success-ink',
  info: 'text-info-ink',
  warning: 'text-warning-ink',
  danger: 'text-destructive-ink',
}
</script>

<template>
  <span
    class="inline-flex w-fit shrink-0 items-center gap-1.5 font-medium whitespace-nowrap transition-colors duration-300"
    :class="[INK[tone], size === 'md' ? 'h-6 text-small' : 'h-5.5 text-xs']"
  >
    <StatusDot :tone="tone" :live="pulse" />
    <slot />
  </span>
</template>
