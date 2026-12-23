<script setup lang="ts">
import type { HTMLAttributes } from 'vue'

import { cn } from '@/lib/utils'

/** A walk-forward round's number in a small circle. */
const props = defineProps<{ round: number; class?: HTMLAttributes['class'] }>()
</script>

<template>
  <span
    :class="
      cn(
        'inline-flex size-4.5 shrink-0 items-center justify-center rounded-full bg-muted text-2xs font-semibold text-muted-foreground',
        props.class,
      )
    "
  >
    {{ round }}
  </span>
</template>
