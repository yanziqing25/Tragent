<script setup lang="ts">
import type { HTMLAttributes } from 'vue'
import { LoaderCircle } from '@lucide/vue'
import { Primitive, type PrimitiveProps } from 'reka-ui'
import { type ButtonVariants, buttonVariants } from '.'
import { cn } from '@/lib/utils'

interface Props extends PrimitiveProps {
  variant?: ButtonVariants['variant']
  size?: ButtonVariants['size']
  /** Waits on its action: a spinner stands in for its icon, and it can't be pressed again. */
  loading?: boolean
  disabled?: boolean
  class?: HTMLAttributes['class']
}

const props = withDefaults(defineProps<Props>(), {
  as: 'button',
})
</script>

<template>
  <Primitive
    :as="as"
    :as-child="asChild"
    :disabled="disabled || loading"
    :class="
      cn(
        buttonVariants({ variant, size }),
        loading && '[&>svg:not(.animate-spin)]:hidden',
        props.class,
      )
    "
  >
    <LoaderCircle v-if="loading" class="animate-spin" />
    <slot />
  </Primitive>
</template>
