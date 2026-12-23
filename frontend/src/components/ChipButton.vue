<script setup lang="ts">
import type { HTMLAttributes } from 'vue'

import { cn } from '@/lib/utils'

/** A small round-ended button that fills in, fetches or toggles one thing; `pressed` makes it a toggle. */
const props = withDefaults(defineProps<{ pressed?: boolean; class?: HTMLAttributes['class'] }>(), {
  pressed: undefined,
})
</script>

<template>
  <button
    type="button"
    :aria-pressed="pressed"
    :class="
      cn(
        'inline-flex h-7 max-w-full min-w-0 cursor-pointer items-center gap-1.5 rounded-full border border-border bg-background px-2.5 text-small text-muted-foreground transition-colors duration-150 hover:border-input hover:text-foreground [&_svg]:size-3 [&_svg]:shrink-0',
        pressed === true && 'text-foreground',
        pressed === false && 'text-faint',
        props.class,
      )
    "
  >
    <slot />
  </button>
</template>
