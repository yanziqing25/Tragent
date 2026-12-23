<script setup lang="ts">
import type { HTMLAttributes } from 'vue'
import { cn } from '@/lib/utils'

/** A placeholder block sized like the content it stands in for, with light sweeping across. */
const props = defineProps<{ class?: HTMLAttributes['class'] }>()
</script>

<template>
  <span
    aria-hidden="true"
    :class="
      cn(
        'block animate-shimmer rounded-md bg-[linear-gradient(90deg,var(--color-muted)_30%,var(--color-border)_50%,var(--color-muted)_70%)] bg-size-[200%_100%]',
        props.class,
      )
    "
  />
</template>
