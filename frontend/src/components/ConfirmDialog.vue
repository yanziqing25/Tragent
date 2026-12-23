<script setup lang="ts">
import type { HTMLAttributes } from 'vue'
import {
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogOverlay,
  AlertDialogPortal,
  AlertDialogRoot,
  AlertDialogTitle,
} from 'reka-ui'

import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

/** Asks before an action: its title, what it touches, a way back, and the action's own buttons. */
const open = defineModel<boolean>('open', { required: true })
const props = defineProps<{
  title: string
  cancel: string
  busy?: boolean
  class?: HTMLAttributes['class']
}>()

// A busy action keeps the dialog until it ends.
const setOpen = (next: boolean) => {
  if (!props.busy) open.value = next
}
</script>

<template>
  <AlertDialogRoot :open="open" @update:open="setOpen">
    <AlertDialogPortal>
      <AlertDialogOverlay class="fixed inset-0 z-50 animate-fade bg-black/45" />
      <AlertDialogContent
        :class="
          cn(
            'fixed top-1/2 left-1/2 z-50 flex max-h-[calc(100dvh-2rem)] w-[calc(100vw-2rem)] max-w-100 -translate-x-1/2 -translate-y-1/2 animate-rise flex-col gap-5 overflow-y-auto rounded-xl bg-card p-6 shadow-[0_12px_32px_rgb(0_0_0/0.18)]',
            props.class,
          )
        "
      >
        <div class="flex flex-col gap-2">
          <AlertDialogTitle class="text-base font-semibold">{{ title }}</AlertDialogTitle>
          <AlertDialogDescription class="leading-relaxed text-muted-foreground">
            <slot />
          </AlertDialogDescription>
          <slot name="note" />
        </div>
        <div class="flex flex-wrap justify-end gap-2">
          <AlertDialogCancel as-child>
            <Button variant="ghost" :disabled="busy">{{ cancel }}</Button>
          </AlertDialogCancel>
          <slot name="actions" />
        </div>
      </AlertDialogContent>
    </AlertDialogPortal>
  </AlertDialogRoot>
</template>
