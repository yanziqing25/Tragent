<script setup lang="ts">
import { usePreferredReducedMotion } from '@vueuse/core'
import { computed, ref, useTemplateRef } from 'vue'

import type { ResearchReportView } from '@/api/types'
import TagLabel from '@/components/TagLabel.vue'
import TextLink from '@/components/TextLink.vue'
import { Card, CardTitle } from '@/components/ui/card'
import { t } from '@/i18n'
import { citedText } from '@/lib/report'

/** What the study read about the company, and where. */
const props = defineProps<{
  summary: string | null
  sources: ResearchReportView['market_context_sources']
}>()

const parts = computed(() => citedText(props.summary ?? '', props.sources))

const rows = useTemplateRef('rows')
const flashing = ref<number>()
const motion = usePreferredReducedMotion()
const showSource = (number: number) => {
  rows.value![number - 1].scrollIntoView({
    behavior: motion.value === 'reduce' ? 'instant' : 'smooth',
    block: 'nearest',
  })
  flashing.value = number
}
</script>

<template>
  <section aria-labelledby="context" class="flex flex-col gap-3">
    <CardTitle id="context">{{ t('report.marketContext') }}</CardTitle>
    <Card pad="flush">
      <p v-if="summary" class="max-w-190 px-4.5 py-4">
        <template v-for="(part, index) in parts" :key="index">
          <sup v-if="typeof part === 'number'" class="text-2xs">
            <TextLink
              tone="brand"
              class="inline text-brand hover:underline"
              :href="`#source-${part}`"
              @click.prevent="showSource(part)"
              >[{{ part }}]</TextLink
            >
          </sup>
          <template v-else>{{ part }}</template>
        </template>
      </p>
      <ul v-if="sources.length" :class="summary && 'border-t border-hairline'">
        <li
          v-for="(source, index) in sources"
          :id="`source-${index + 1}`"
          :key="source.id"
          ref="rows"
          class="grid grid-cols-[1.75rem_auto_minmax(0,1fr)] items-baseline gap-x-3 gap-y-0.5 border-b border-hairline px-4.5 py-3 transition-colors duration-150 last:border-0 hover:bg-surface lg:grid-cols-[1.75rem_auto_minmax(0,1fr)_auto]"
          :class="flashing === index + 1 && 'animate-flash'"
          @animationend="flashing = undefined"
        >
          <span class="figures text-small text-faint">[{{ index + 1 }}]</span>
          <TagLabel>{{ t(`report.sources.${source.source_type}`) }}</TagLabel>
          <span class="flex min-w-0 flex-col gap-0.5">
            <TextLink
              v-if="source.url"
              tone="brand"
              :href="source.url"
              target="_blank"
              rel="noopener noreferrer"
            >
              {{ source.title }}
            </TextLink>
            <span v-else>{{ source.title }}</span>
            <span class="line-clamp-2 text-small text-muted-foreground">{{ source.excerpt }}</span>
          </span>
          <span class="col-start-3 figures text-small text-faint lg:col-start-4">
            {{ source.source }} · {{ source.published_at }}
          </span>
        </li>
      </ul>
    </Card>
  </section>
</template>
