<script setup lang="ts">
import type { HTMLAttributes } from 'vue'
import { Primitive, type PrimitiveProps } from 'reka-ui'

import { cn } from '@/lib/utils'

/** A link in running text: quiet, small grey for a way out or a side step; brand, for a thing
 * by its name, turning to the brand's colour on hover. */
interface Props extends PrimitiveProps {
  tone: 'quiet' | 'brand'
  class?: HTMLAttributes['class']
}

const props = withDefaults(defineProps<Props>(), { as: 'a' })

const TONE = {
  quiet: 'text-small text-muted-foreground hover:text-foreground',
  brand: 'font-medium hover:text-brand',
} as const
</script>

<template>
  <Primitive
    :as="as"
    :as-child="asChild"
    :class="
      cn(
        'inline-flex w-fit cursor-pointer items-center gap-1.5 transition-colors duration-150 [&_svg]:size-3.5',
        TONE[tone],
        props.class,
      )
    "
  >
    <slot />
  </Primitive>
</template>
