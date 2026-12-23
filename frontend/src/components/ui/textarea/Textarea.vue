<script setup lang="ts">
import type { HTMLAttributes } from 'vue'
import { cn } from '@/lib/utils'

const props = defineProps<{ class?: HTMLAttributes['class'] }>()
const model = defineModel<string>({ default: '' })
</script>

<template>
  <textarea
    v-model="model"
    :class="
      cn(
        'w-full resize-y rounded-lg border border-input bg-background px-3 py-2.5 text-sm transition-colors duration-150 placeholder:text-faint disabled:opacity-60',
        props.class,
      )
    "
  />
</template>
