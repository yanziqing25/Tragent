<script setup lang="ts">
import type { HTMLAttributes } from 'vue'
import { CircleAlert } from '@lucide/vue'

import { cn } from '@/lib/utils'

/** A sentence that needs attention now, with an icon before it and room for a button after. */
const props = defineProps<{
  variant: 'warning' | 'destructive'
  class?: HTMLAttributes['class']
}>()

const VARIANT = {
  warning: 'bg-warning-soft text-warning-ink',
  destructive: 'bg-destructive-soft text-destructive-ink',
} as const
</script>

<template>
  <div
    role="alert"
    :class="
      cn(
        'flex w-full items-start gap-3 rounded-xl border border-transparent px-4 py-3 text-sm [&>svg]:size-4 [&>svg]:shrink-0 [&>svg]:translate-y-0.5',
        VARIANT[variant],
        props.class,
      )
    "
  >
    <slot name="icon"><CircleAlert /></slot>
    <div class="flex-1"><slot /></div>
    <slot name="action" />
  </div>
</template>
