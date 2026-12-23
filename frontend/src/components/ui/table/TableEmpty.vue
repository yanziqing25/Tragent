<script setup lang="ts">
import type { HTMLAttributes } from 'vue'
import { EmptyState } from '@/components/ui/empty'
import { cn } from '@/lib/utils'

const props = defineProps<{ class?: HTMLAttributes['class']; colspan: number }>()
</script>

<template>
  <tr class="border-b border-hairline">
    <td :class="cn('align-middle', props.class)" :colspan="colspan">
      <!-- Stays in view when the table is wider than the screen and scrolls sideways. -->
      <EmptyState class="sticky left-0 w-full max-w-[calc(100vw-2rem)] sm:max-w-[calc(100vw-3rem)]">
        <slot />
      </EmptyState>
    </td>
  </tr>
</template>
