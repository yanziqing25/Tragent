<script setup lang="ts">
import type { HTMLAttributes } from 'vue'

import { cn } from '@/lib/utils'

/** A card's closing strip, a step greyer than the card, for what to do next. */
const props = defineProps<{ class?: HTMLAttributes['class'] }>()
</script>

<template>
  <div
    :class="cn('flex flex-col gap-3 border-t border-hairline bg-surface px-5 py-3.5', props.class)"
  >
    <slot />
  </div>
</template>
