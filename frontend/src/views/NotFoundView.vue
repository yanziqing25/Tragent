<script setup lang="ts">
import { ArrowLeft } from '@lucide/vue'

import PageTitle from '@/components/PageTitle.vue'
import { Button } from '@/components/ui/button'
import { t } from '@/i18n'

// Each digit is a 3 × 5 grid of candles; a lit cell draws the digit, an unlit one stays a stub.
const SHAPES: Record<string, number[]> = {
  '4': [1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1],
  '0': [1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1],
}
// Rises and falls in a fixed order, so the digits read like a session.
const TONE = [
  1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1,
]

let lit = 0
const digits = ['4', '0', '4'].map((digit, d) =>
  SHAPES[digit].map((on, i) => {
    if (!on) return { tone: 'text-border', top: 12, bottom: 20, bodyY: 14, bodyH: 4, delay: '0s' }
    const k = d * 15 + i
    const up = TONE[lit % TONE.length]
    return {
      tone: up ? 'text-success' : 'text-destructive',
      top: 2 + ((k * 7) % 6),
      bottom: 30 - ((k * 5) % 6),
      bodyY: 7 + ((k * 3) % 5),
      bodyH: 14 + ((k * 11) % 7),
      delay: `${(0.04 * lit++).toFixed(2)}s`,
    }
  }),
)
</script>

<template>
  <main class="flex flex-col items-center gap-7 px-4 pt-20 pb-16 text-center sm:px-6">
    <div role="img" aria-label="404" class="flex gap-6 sm:gap-9">
      <div
        v-for="(cells, d) in digits"
        :key="d"
        class="grid grid-cols-3 gap-x-1.5 gap-y-1.5 sm:gap-x-2"
      >
        <svg
          v-for="(cell, i) in cells"
          :key="i"
          viewBox="0 0 24 32"
          aria-hidden="true"
          class="h-7 w-5 animate-pop transition-transform duration-150 hover:-translate-y-0.5 sm:h-8 sm:w-6"
          :class="cell.tone"
          :style="{ animationDelay: cell.delay }"
        >
          <line
            x1="12"
            x2="12"
            :y1="cell.top"
            :y2="cell.bottom"
            stroke="currentColor"
            stroke-width="1.5"
            stroke-linecap="round"
          />
          <rect x="5" :y="cell.bodyY" width="14" :height="cell.bodyH" rx="2" fill="currentColor" />
        </svg>
      </div>
    </div>
    <PageTitle class="animate-rise [animation-delay:0.9s]">{{ t('notFound.title') }}</PageTitle>
    <Button as-child class="animate-rise [animation-delay:1.05s]">
      <RouterLink :to="{ name: 'account' }"><ArrowLeft /> {{ t('notFound.back') }}</RouterLink>
    </Button>
  </main>
</template>
