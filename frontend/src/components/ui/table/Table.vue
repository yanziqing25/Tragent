<script setup lang="ts">
import { useTemplateRef } from 'vue'
import { LoaderCircle } from '@lucide/vue'
import { useInfiniteScroll } from '@vueuse/core'

const props = defineProps<{
  more?: boolean
  load?: () => Promise<void>
}>()

const box = useTemplateRef('box')
const scroll =
  props.load &&
  useInfiniteScroll(box, props.load, {
    distance: 120,
    canLoadMore: () => props.more,
  })
</script>

<template>
  <div
    ref="box"
    class="relative w-full overflow-auto"
    :class="
      scroll &&
      'max-h-104 border-t border-hairline [&_th]:sticky [&_th]:top-0 [&_th]:z-10 [&_th]:bg-card [&_th]:shadow-[inset_0_-1px_0_var(--color-border)] [&_thead_tr]:border-0'
    "
  >
    <table class="stack w-full border-collapse text-small">
      <slot />
    </table>
    <div
      v-if="scroll?.isLoading.value"
      class="flex h-11 items-center justify-center text-muted-foreground"
    >
      <LoaderCircle class="size-4 animate-spin" />
    </div>
  </div>
</template>
