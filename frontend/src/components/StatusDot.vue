<script setup lang="ts">
import type { Tone } from '@/lib/status'

/** A state's dot; a live state sends a ring out of it. */
withDefaults(defineProps<{ tone: Tone; live?: boolean; size?: 'sm' | 'md' | 'lg' }>(), {
  size: 'sm',
})

const FILL: Record<Tone, string> = {
  neutral: 'bg-faint',
  success: 'bg-success',
  info: 'bg-brand',
  warning: 'bg-warning',
  danger: 'bg-destructive',
}
const SIZE = { sm: 'size-1.5', md: 'size-2', lg: 'size-2.5' } as const
</script>

<template>
  <span aria-hidden="true" class="relative shrink-0" :class="SIZE[size]">
    <span v-if="live" class="absolute inset-0 animate-ring rounded-full" :class="FILL[tone]" />
    <span
      class="absolute inset-0 rounded-full transition-colors duration-300"
      :class="FILL[tone]"
    />
  </span>
</template>
