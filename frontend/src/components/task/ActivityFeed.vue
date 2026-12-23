<script setup lang="ts">
import { ChevronDown } from '@lucide/vue'
import { computed, reactive, ref } from 'vue'

import type { Activity } from '@/api/types'
import DisclosureRow from '@/components/DisclosureRow.vue'
import StatusDot from '@/components/StatusDot.vue'
import TagLabel from '@/components/TagLabel.vue'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { EmptyState } from '@/components/ui/empty'
import { t } from '@/i18n'
import { feedItem } from '@/lib/activity'
import { signTone } from '@/lib/formatters'

/** What the Agents have done, oldest first, and what they are doing now while a worker runs. */
const props = defineProps<{ items: Activity[]; now: string | null; daily: boolean }>()

// The latest steps stay in view; earlier ones fold away behind one row.
const RECENT = 5

const feed = computed(() =>
  props.items.map((activity, index) => {
    const item = feedItem(activity, props.daily)
    return { ...item, index, details: Boolean(item.formula || item.text || item.stats.length) }
  }),
)
const earlier = ref(false)
const hidden = computed(() => (earlier.value ? 0 : Math.max(0, feed.value.length - RECENT)))
const shown = computed(() => feed.value.slice(hidden.value))

// A row the user has not touched is open while it is the newest, or when the Critic sent something back.
const toggled = reactive(new Map<number, boolean>())
const isOpen = (item: (typeof feed.value)[number]) =>
  toggled.get(item.index) ?? (item.sentBack || item.index === feed.value.length - 1)
</script>

<template>
  <Card as="section" pad="list" raised :aria-label="t('study.feed.title')">
    <Button
      v-if="feed.length > RECENT"
      variant="ghost"
      class="w-full justify-start px-3 text-small font-normal hover:bg-surface"
      @click="earlier = !earlier"
    >
      <ChevronDown
        class="size-3.5! transition-transform duration-200"
        :class="earlier && 'rotate-180'"
      />
      {{
        earlier ? t('study.feed.hideEarlier') : t('study.feed.showEarlier', feed.length - RECENT)
      }}
    </Button>
    <TransitionGroup tag="ol" name="list">
      <DisclosureRow
        v-for="item in shown"
        :key="item.index"
        :open="item.details && isOpen(item)"
        :details="item.details"
        class="grid-cols-[1rem_minmax(0,1fr)_auto_auto_0.875rem] gap-x-2.5"
        @update:open="(open) => toggled.set(item.index, open)"
      >
        <StatusDot :tone="item.agent === 'critic' ? 'warning' : 'neutral'" size="md" />
        <span class="flex min-w-0 items-center gap-2">
          <TagLabel :tone="item.agent === 'critic' ? 'warning' : 'neutral'">
            {{ t(`study.feed.${item.agent}`) }}
          </TagLabel>
          <span class="truncate font-medium">{{ item.title }}</span>
        </span>
        <span
          class="figures text-small font-medium"
          :class="signTone(item.change) || 'text-muted-foreground'"
        >
          {{ item.headline }}
        </span>
        <span class="figures text-xs text-faint">{{ item.time }}</span>
        <template #details>
          <div class="flex flex-col gap-2 pr-3 pb-3 pl-9.5">
            <code v-if="item.formula" class="font-mono text-code wrap-anywhere">
              {{ item.formula }}
            </code>
            <p
              v-if="item.text"
              :class="item.sentBack ? 'text-warning-ink' : 'text-muted-foreground'"
            >
              {{ item.text }}
            </p>
            <span v-if="item.stats.length" class="flex flex-wrap gap-1.5 figures text-xs">
              <span
                v-for="stat in item.stats"
                :key="stat.label"
                class="inline-flex h-5.5 items-center gap-1 rounded-md bg-muted px-2"
              >
                <span class="text-faint">{{ stat.label }}</span>
                {{ stat.value }}
              </span>
            </span>
          </div>
        </template>
      </DisclosureRow>
    </TransitionGroup>
    <p
      v-if="now"
      aria-live="polite"
      class="grid min-h-10 grid-cols-[1rem_minmax(0,1fr)_auto] items-center gap-x-2.5 px-3 text-info-ink"
    >
      <StatusDot tone="info" live size="md" />
      <span class="font-medium">{{ now }}</span>
      <span class="figures text-xs">{{ t('study.feed.now') }}</span>
    </p>
    <EmptyState v-else-if="!feed.length">{{ t('study.feed.empty') }}</EmptyState>
  </Card>
</template>
