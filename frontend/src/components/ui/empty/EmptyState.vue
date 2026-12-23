<script setup lang="ts">
import type { HTMLAttributes } from 'vue'

import { cn } from '@/lib/utils'

/** What a place says while it has nothing to show. */
const props = defineProps<{ class?: HTMLAttributes['class'] }>()
</script>

<template>
  <p :class="cn('p-8 text-center text-sm text-muted-foreground', props.class)">
    <slot />
  </p>
</template>
