<script setup lang="ts">
import { computed } from 'vue'

import type { DeploymentView } from '@/api/types'

/** A deployment's live equity against its backtest replay, from the capital it started with. */
const props = defineProps<{ deployment: DeploymentView }>()

const WIDTH = 120
const HEIGHT = 32

const lines = computed(() => {
  const { capital, equity_curve, replay_curve } = props.deployment
  const live = [capital, ...equity_curve]
  const replay = [capital, ...replay_curve]
  if (live.length < 2) return null
  const values = [...live, ...replay]
  const low = Math.min(...values)
  const span = Math.max(...values) - low || 1
  const points = (series: number[]) =>
    series
      .map((value, i) => {
        const x = (i / (series.length - 1)) * WIDTH
        const y = HEIGHT - 2 - ((value - low) / span) * (HEIGHT - 4)
        return `${x.toFixed(1)},${y.toFixed(1)}`
      })
      .join(' ')
  return { live: points(live), replay: replay.length > 1 ? points(replay) : null }
})
</script>

<template>
  <svg
    v-if="lines"
    aria-hidden="true"
    :viewBox="`0 0 ${WIDTH} ${HEIGHT}`"
    preserveAspectRatio="none"
    class="block h-8 w-34 animate-fade overflow-visible"
  >
    <polyline
      v-if="lines.replay"
      :points="lines.replay"
      fill="none"
      stroke-width="1.25"
      stroke-dasharray="3 2"
      vector-effect="non-scaling-stroke"
      class="stroke-faint"
    />
    <polyline
      :points="lines.live"
      fill="none"
      stroke-width="1.75"
      stroke-linejoin="round"
      vector-effect="non-scaling-stroke"
      :class="deployment.status === 'active' ? 'stroke-brand' : 'stroke-faint'"
    />
  </svg>
</template>
