<script setup lang="ts">
import type { HTMLAttributes } from 'vue'
import { cn } from '@/lib/utils'

const props = defineProps<{ class?: HTMLAttributes['class'] }>()
const model = defineModel<string>({ default: '' })
</script>

<template>
  <input
    v-model="model"
    :class="
      cn(
        'h-10 w-full rounded-lg border border-input bg-background px-3 text-sm transition-colors duration-150 placeholder:text-faint disabled:opacity-60',
        props.class,
      )
    "
  />
</template>
