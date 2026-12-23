<script setup lang="ts">
import { Info } from '@lucide/vue'

import HoverTip from '@/components/HoverTip.vue'

/** A rule or a figure behind what is shown, read on hover or focus. */
defineProps<{ text: string; label: string }>()
</script>

<template>
  <HoverTip :text="text" open-on-click>
    <button
      type="button"
      :aria-label="label"
      class="inline-flex size-5 cursor-help items-center justify-center rounded-full align-middle text-faint transition-colors duration-150 hover:text-foreground"
    >
      <Info class="size-3.5" />
    </button>
  </HoverTip>
</template>
