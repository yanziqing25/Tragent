<script setup lang="ts">
import { TriangleAlert } from '@lucide/vue'
import { computed, reactive } from 'vue'

import type { ResearchReportView } from '@/api/types'
import DisclosureRow from '@/components/DisclosureRow.vue'
import StatusBadge from '@/components/StatusBadge.vue'
import { Card, CardTitle } from '@/components/ui/card'
import { t } from '@/i18n'
import { warningText } from '@/lib/notices'
import { criticVerdict } from '@/lib/status'

/** The Critic's verdicts in order, beside the study's limitations and data warnings. */
const props = defineProps<{ report: ResearchReportView }>()

// The verdicts on the candidates proposed before each round's lock, whose round a daily study
// names, then those on the report's drafts.
const reviews = computed(() => {
  const proposals = props.report.lock_reviews.map(({ round, review }, index, all) => {
    const n = all.slice(0, index + 1).filter((item) => item.round === round).length
    const stage =
      props.report.bar_interval === '1d'
        ? t('report.roundProposal', { round, n })
        : t('report.proposal', { n })
    return { ...review, stage }
  })
  const drafts = props.report.critic_reviews.map((review, index) => ({
    ...review,
    stage: t('report.draft', { n: index + 1 }),
  }))
  return [...proposals, ...drafts].map((review) => ({
    ...review,
    verdict: criticVerdict(review.verdict),
    details: Boolean(review.issues.length || review.required_revision),
  }))
})

// Every review starts as one line; the user opens the ones to read.
const opened = reactive(new Set<number>())
const isOpen = (index: number) => reviews.value[index].details && opened.has(index)
</script>

<template>
  <div class="flex flex-wrap items-start gap-6">
    <section
      v-if="reviews.length"
      aria-labelledby="critic"
      class="flex min-w-0 flex-[999_1_560px] flex-col gap-3"
    >
      <CardTitle id="critic">{{ t('report.critic') }}</CardTitle>
      <Card as="ol" pad="list">
        <DisclosureRow
          v-for="(review, index) in reviews"
          :key="index"
          :open="isOpen(index)"
          :details="review.details"
          class="grid-cols-[auto_minmax(0,1fr)_0.875rem] gap-x-3 py-2"
          @update:open="(open) => (open ? opened.add(index) : opened.delete(index))"
        >
          <span class="flex items-center gap-2">
            <span class="font-medium whitespace-nowrap">{{ review.stage }}</span>
            <StatusBadge :tone="review.verdict.tone">{{ review.verdict.label }}</StatusBadge>
          </span>
          <!-- A closed summary is one line beside the verdict; a full one takes its own line. -->
          <span
            class="text-muted-foreground"
            :class="review.details && !isOpen(index) ? 'truncate' : 'col-span-3 row-start-2 pt-1'"
          >
            {{ review.summary }}
          </span>
          <template #details>
            <div class="flex flex-col gap-2 px-3 pb-3">
              <ul v-if="review.issues.length" class="list-disc pl-5 text-muted-foreground">
                <li v-for="issue in review.issues" :key="issue">{{ issue }}</li>
              </ul>
              <p v-if="review.required_revision" class="text-warning-ink">
                {{ review.required_revision }}
              </p>
            </div>
          </template>
        </DisclosureRow>
      </Card>
    </section>
    <section
      v-if="report.limitations.length || report.warnings.length"
      aria-labelledby="limits"
      class="flex min-w-0 flex-[1_1_320px] flex-col gap-3"
    >
      <CardTitle id="limits">{{ t('report.limitations') }}</CardTitle>
      <Card class="flex flex-col gap-3">
        <ul
          v-if="report.limitations.length"
          class="flex list-disc flex-col gap-1.5 pl-4.5 text-prose"
        >
          <li v-for="item in report.limitations" :key="item">{{ item }}</li>
        </ul>
        <ul
          v-if="report.warnings.length"
          class="flex flex-col gap-1.5 text-warning-ink"
          :class="report.limitations.length > 0 && 'border-t border-hairline pt-3'"
        >
          <li v-for="(item, index) in report.warnings" :key="index" class="flex gap-2">
            <TriangleAlert aria-hidden="true" class="mt-0.5 size-4 shrink-0 text-warning" />
            {{ warningText(item) }}
          </li>
        </ul>
      </Card>
    </section>
  </div>
</template>
