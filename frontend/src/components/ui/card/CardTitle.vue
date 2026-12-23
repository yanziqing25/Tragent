<script setup lang="ts">
import type { HTMLAttributes } from 'vue'

import { cn } from '@/lib/utils'

/** The title of a card, or of the section a card sits in. */
const props = defineProps<{ class?: HTMLAttributes['class'] }>()
</script>

<template>
  <h2 :class="cn('text-base font-semibold', props.class)">
    <slot />
  </h2>
</template>
