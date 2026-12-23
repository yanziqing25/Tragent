<script setup lang="ts">
import { TooltipContent, TooltipPortal, TooltipRoot, TooltipTrigger } from 'reka-ui'
import { ref } from 'vue'

/** A hint on the element it wraps, read on hover or focus; no text, no hint. */
defineProps<{ text?: string | null; openOnClick?: boolean }>()
const open = ref(false)
</script>

<template>
  <TooltipRoot v-model:open="open" :disabled="!text" :disable-closing-trigger="openOnClick">
    <TooltipTrigger as-child @click="openOnClick && (open = !open)">
      <slot />
    </TooltipTrigger>
    <TooltipPortal>
      <TooltipContent :side-offset="6" class="z-50 max-w-80 animate-fade floating px-3 py-2">
        {{ text }}
      </TooltipContent>
    </TooltipPortal>
  </TooltipRoot>
</template>
