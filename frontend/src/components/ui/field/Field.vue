<script setup lang="ts">
import type { HTMLAttributes } from 'vue'

import { cn } from '@/lib/utils'

/** A form control under its name; `muted` greys the name of one that does not apply now. */
const props = defineProps<{ label: string; muted?: boolean; class?: HTMLAttributes['class'] }>()
</script>

<template>
  <label :class="cn('flex flex-col gap-1.5', props.class)">
    <span class="font-medium transition-colors duration-150" :class="muted && 'text-faint'">
      {{ label }}
    </span>
    <slot />
  </label>
</template>
