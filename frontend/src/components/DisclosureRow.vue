<script setup lang="ts">
import type { HTMLAttributes } from 'vue'
import { ChevronDown } from '@lucide/vue'
import { CollapsibleRoot, CollapsibleTrigger } from 'reka-ui'

import { CollapsibleContent } from '@/components/ui/collapsible'
import { cn } from '@/lib/utils'

/** A list's row that opens on its details, when it has any. `class` lays out the row's own line,
 * a grid whose last column holds the chevron. */
const open = defineModel<boolean>('open', { required: true })
const props = defineProps<{ details: boolean; class: HTMLAttributes['class'] }>()
</script>

<template>
  <CollapsibleRoot
    v-model:open="open"
    as="li"
    :disabled="!details"
    class="rounded-lg transition-colors data-[state=open]:bg-surface"
  >
    <CollapsibleTrigger
      :class="
        cn('grid min-h-10 w-full items-center px-3 text-left enabled:cursor-pointer', props.class)
      "
    >
      <slot />
      <ChevronDown
        aria-hidden="true"
        class="-col-start-2 row-start-1 size-3.5 text-faint transition-transform duration-200"
        :class="[!details && 'invisible', open && 'rotate-180']"
      />
    </CollapsibleTrigger>
    <CollapsibleContent>
      <slot name="details" />
    </CollapsibleContent>
  </CollapsibleRoot>
</template>
