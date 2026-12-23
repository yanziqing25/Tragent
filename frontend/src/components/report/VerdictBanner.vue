<script setup lang="ts">
import { Minus, X } from '@lucide/vue'

import type { Outcome } from '@/lib/report'

/** How a study that selected nothing came out. */
defineProps<Outcome>()
</script>

<template>
  <section
    class="flex items-center gap-3.5 rounded-xl px-5 py-4"
    :class="
      tone === 'danger'
        ? 'bg-destructive-soft text-destructive-ink'
        : 'border border-border bg-card'
    "
  >
    <span
      aria-hidden="true"
      class="flex size-8 shrink-0 animate-pop items-center justify-center rounded-full"
      :class="
        tone === 'danger'
          ? 'bg-destructive text-white dark:text-zinc-950'
          : 'bg-muted text-muted-foreground'
      "
    >
      <X v-if="tone === 'danger'" class="size-4" :stroke-width="2.5" />
      <Minus v-else class="size-4" :stroke-width="2.5" />
    </span>
    <span class="text-md font-semibold">{{ title }}</span>
  </section>
</template>
