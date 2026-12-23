<script setup lang="ts">
import type { HTMLAttributes } from 'vue'
import { Primitive, type PrimitiveProps } from 'reka-ui'

import { cn } from '@/lib/utils'

/** A surface on the page. Its room: flush for a table or rows that reach its edges, list for rows
 * that pad themselves, content for anything else, hero for a page's lead figures. */
interface Props extends PrimitiveProps {
  pad?: 'flush' | 'list' | 'content' | 'hero'
  raised?: boolean
  class?: HTMLAttributes['class']
}

const props = withDefaults(defineProps<Props>(), { as: 'div', pad: 'content' })

const PAD = {
  flush: 'overflow-hidden',
  list: 'p-2',
  content: 'p-4',
  hero: 'p-5 sm:px-7 sm:py-6',
} as const
</script>

<template>
  <Primitive
    :as="as"
    :as-child="asChild"
    :class="
      cn(
        'rounded-xl border border-border bg-card',
        raised ? 'shadow-raised' : 'shadow-card',
        PAD[pad],
        props.class,
      )
    "
  >
    <slot />
  </Primitive>
</template>
