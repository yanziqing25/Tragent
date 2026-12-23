<script setup lang="ts">
import type { HTMLAttributes } from 'vue'

import { cn } from '@/lib/utils'

/** A page's own heading. */
const props = defineProps<{ class?: HTMLAttributes['class'] }>()
</script>

<template>
  <h1 :class="cn('text-title font-semibold tracking-tight', props.class)">
    <slot />
  </h1>
</template>
