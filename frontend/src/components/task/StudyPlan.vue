<script setup lang="ts">
import { computed } from 'vue'

import type { ResearchGoalView, TaskProgress } from '@/api/types'
import { Card } from '@/components/ui/card'
import { t } from '@/i18n'
import { signTone } from '@/lib/formatters'
import { studyPlan } from '@/lib/progress'

/** The study's steps in order, the one in progress marked while a worker runs it. */
const props = defineProps<{
  goal: ResearchGoalView
  /** Null until the goal is confirmed, when every step is still ahead. */
  progress: TaskProgress | null
  live: boolean
}>()

const steps = computed(() => studyPlan(props.goal, props.progress))

const MARK = {
  done: 'border-success bg-success',
  active: 'border-brand',
  sentBack: 'border-warning bg-warning',
  upcoming: 'border-input',
} as const
</script>

<template>
  <Card as="ol" :aria-label="t('study.title')" class="flex flex-col gap-2.5 text-small">
    <li
      v-for="(step, index) in steps"
      :key="step.title"
      class="flex animate-rise items-center gap-2.5"
      :class="{
        'font-medium': step.state === 'active',
        'text-muted-foreground': step.state === 'upcoming',
      }"
      :style="{ animationDelay: `${index * 40}ms` }"
    >
      <span aria-hidden="true" class="relative size-3.5 shrink-0">
        <span
          v-if="step.state === 'active' && live"
          class="absolute inset-0 animate-ring rounded-full border-2 border-brand"
        />
        <span
          class="absolute inset-0 rounded-full border-2 transition-colors duration-300"
          :class="MARK[step.state]"
        />
      </span>
      <span class="flex-1">{{ step.title }}</span>
      <span
        v-if="step.note"
        class="figures font-normal whitespace-nowrap"
        :class="
          step.state === 'sentBack' ? 'text-warning-ink' : signTone(step.change) || 'text-faint'
        "
      >
        {{ step.note }}
      </span>
    </li>
  </Card>
</template>
