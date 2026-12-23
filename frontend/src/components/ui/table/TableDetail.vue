<script setup lang="ts">
import type { HTMLAttributes } from 'vue'
import { CollapsibleRoot } from 'reka-ui'

import { CollapsibleContent } from '@/components/ui/collapsible'

/** A row's details under it, across the whole table, sliding open and shut like any list's. */
const props = defineProps<{ open: boolean; colspan: number; class?: HTMLAttributes['class'] }>()
</script>

<template>
  <tr data-detail class="bg-surface" :class="open && 'border-b border-hairline'">
    <td :colspan="colspan" class="p-0 max-lg:block">
      <CollapsibleRoot :open="open">
        <CollapsibleContent>
          <div :class="props.class">
            <slot />
          </div>
        </CollapsibleContent>
      </CollapsibleRoot>
    </td>
  </tr>
</template>
