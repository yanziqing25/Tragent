<script setup lang="ts">
import StatusDot from '@/components/StatusDot.vue'

/** What a worker is doing right now, with a pulsing dot. */
defineProps<{ title: string }>()
</script>

<template>
  <div
    aria-live="polite"
    class="flex items-center gap-3.5 rounded-xl border border-info-soft bg-info-soft/40 px-5 py-4"
  >
    <StatusDot tone="info" live size="lg" />
    <Transition
      mode="out-in"
      enter-active-class="transition duration-200"
      enter-from-class="opacity-0 translate-y-1"
      leave-active-class="transition duration-150"
      leave-to-class="opacity-0"
    >
      <span :key="title" class="flex-1">{{ title }}</span>
    </Transition>
    <span class="text-xs font-medium tracking-wide text-info-ink">LIVE</span>
  </div>
</template>
