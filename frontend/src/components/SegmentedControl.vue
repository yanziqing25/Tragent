<script setup lang="ts" generic="T extends string">
import { ToggleGroupItem, ToggleGroupRoot, type AcceptableValue } from 'reka-ui'

import type { Tone } from '@/lib/status'
import { cn } from '@/lib/utils'

/** One of a few choices side by side; `block` fills its row and stands a little taller. */
const value = defineModel<T>({ required: true })
defineProps<{
  options: readonly { value: T; label: string; tone?: Tone }[]
  label: string
  block?: boolean
}>()

const INK: Record<Tone, string> = {
  neutral: 'data-[state=on]:text-foreground',
  success: 'data-[state=on]:text-success-ink',
  info: 'data-[state=on]:text-info-ink',
  warning: 'data-[state=on]:text-warning-ink',
  danger: 'data-[state=on]:text-destructive-ink',
}

// Pressing the chosen option again keeps it chosen.
const choose = (next: AcceptableValue) => {
  if (next) value.value = next as T
}
</script>

<template>
  <ToggleGroupRoot
    :model-value="value"
    type="single"
    :aria-label="label"
    :class="cn('inline-flex rounded-lg bg-zinc-200/60 p-0.75 dark:bg-muted', block && 'flex')"
    @update:model-value="choose"
  >
    <ToggleGroupItem
      v-for="option in options"
      :key="option.value"
      :value="option.value"
      :class="
        cn(
          'h-6.5 cursor-pointer rounded-md px-3 text-small font-medium text-muted-foreground transition-colors duration-150 hover:text-foreground data-[state=on]:bg-background data-[state=on]:shadow-[0_1px_2px_rgb(0_0_0/0.08)]',
          INK[option.tone ?? 'info'],
          block && 'h-7.5 flex-1',
        )
      "
    >
      {{ option.label }}
    </ToggleGroupItem>
  </ToggleGroupRoot>
</template>
