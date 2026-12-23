<script setup lang="ts">
import { computed, ref } from 'vue'
import { useRouter } from 'vue-router'
import { ArrowRight, ChartLine, ChevronLeft, ChevronRight } from '@lucide/vue'

import type { ResearchTaskSummary, TaskStatus } from '@/api/types'
import ChipButton from '@/components/ChipButton.vue'
import PageFrame from '@/components/PageFrame.vue'
import StatusBadge from '@/components/StatusBadge.vue'
import { Alert } from '@/components/ui/alert'
import { Button, buttonVariants } from '@/components/ui/button'
import { Card, CardHeader } from '@/components/ui/card'
import { EmptyState } from '@/components/ui/empty'
import { Field } from '@/components/ui/field'
import { Skeleton } from '@/components/ui/skeleton'
import { Textarea } from '@/components/ui/textarea'
import { t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { formatPercent, formatUpdated, signTone } from '@/lib/formatters'
import { taskStatus } from '@/lib/status'
import { PAGE_SIZE, useStartResearch, useTaskList, useUnfinishedTasks } from '@/queries/research'

const MAX_REQUEST = 2000
const EXAMPLES = ['rsi', 'macd', 'intraday'] as const

const router = useRouter()
const request = ref('')
const offset = ref(0)
const tasks = useTaskList(offset)
const unfinished = useUnfinishedTasks()
const start = useStartResearch()
// What a task waiting on the user asks of them.
const ASKS: Partial<Record<TaskStatus, string>> = {
  awaiting_clarification: 'research.answer',
  awaiting_confirmation: 'research.reviewGoal',
}
const ACTIVE: TaskStatus[] = ['awaiting_clarification', 'awaiting_confirmation', 'running']

const card = (task: ResearchTaskSummary) => ({
  ...task,
  state: taskStatus(task),
  // A decision the user already made is with the worker.
  ask: !task.run_state && ASKS[task.status] ? t(ASKS[task.status]!) : null,
})
const rows = computed(() => (tasks.data.value ?? []).map(card))
// The unfinished tasks lead the first page: those waiting on the user first, then the running.
const active = computed(() =>
  offset.value
    ? []
    : (unfinished.data.value ?? []).map(card).sort((a, b) => Number(!!b.ask) - Number(!!a.ask)),
)
const history = computed(() => rows.value.filter((task) => !ACTIVE.includes(task.status)))
const paged = computed(() => offset.value > 0 || rows.value.length === PAGE_SIZE)

const submit = async () => {
  const text = request.value.trim()
  if (!text) return
  const task = await start.mutateAsync(text).catch(() => null)
  if (!task) return
  request.value = ''
  await router.push({ name: 'task', params: { threadId: task.thread_id } })
}
</script>

<template>
  <PageFrame :title="t('research.title')">
    <TransitionGroup
      v-if="active.length"
      tag="ul"
      name="list"
      :aria-label="t('research.inProgress')"
      class="grid animate-rise grid-cols-[repeat(auto-fill,minmax(min(100%,20rem),1fr))] gap-4 [animation-delay:40ms]"
    >
      <li v-for="task in active" :key="task.thread_id">
        <Card
          as-child
          raised
          class="flex h-full flex-col gap-2.5 transition-colors duration-150 hover:border-input"
        >
          <RouterLink :to="{ name: 'task', params: { threadId: task.thread_id } }">
            <span class="flex items-center justify-between gap-3">
              <StatusBadge :tone="task.state.tone" :pulse="task.state.pulse">
                {{ task.state.label }}
              </StatusBadge>
              <span class="figures text-small text-faint">
                {{ formatUpdated(task.updated_at) }}
              </span>
            </span>
            <span class="text-md font-semibold">{{ task.request_summary }}</span>
            <span v-if="task.ask" class="mt-auto flex justify-end pt-1">
              <span :class="buttonVariants({ size: 'sm' })">
                {{ task.ask }}
                <ArrowRight />
              </span>
            </span>
            <span
              v-else-if="task.state.pulse"
              aria-hidden="true"
              class="relative mt-auto h-[3px] overflow-hidden rounded-full bg-info-soft"
            >
              <span class="absolute inset-y-0 left-0 w-2/5 animate-slide rounded-full bg-brand" />
            </span>
          </RouterLink>
        </Card>
      </li>
    </TransitionGroup>

    <Card
      as="form"
      @submit.prevent="submit"
      class="flex animate-rise flex-col gap-3 transition-shadow duration-200 [animation-delay:60ms] focus-within:shadow-raised"
    >
      <Field :label="t('research.newRequest')" class="gap-3">
        <Textarea
          v-model="request"
          :rows="3"
          :maxlength="MAX_REQUEST"
          :disabled="start.isLoading.value"
          class="min-h-20"
          :placeholder="t('research.placeholder')"
          @keydown.enter.ctrl.prevent="submit"
          @keydown.enter.meta.prevent="submit"
        />
      </Field>
      <Alert v-if="start.error.value" variant="destructive">
        {{ errorMessage(start.error.value) }}
      </Alert>
      <div class="flex flex-wrap items-center gap-2">
        <span class="text-small text-faint">{{ t('research.examples') }}</span>
        <ChipButton
          v-for="example in EXAMPLES"
          :key="example"
          @click="request = t(`research.exampleList.${example}.prompt`)"
        >
          <ChartLine />
          {{ t(`research.exampleList.${example}.label`) }}
        </ChipButton>
        <span class="flex flex-1 items-center justify-end gap-3">
          <span class="figures text-small whitespace-nowrap text-faint">
            {{ request.length }} / {{ MAX_REQUEST }}
          </span>
          <span class="hidden items-center gap-1 text-xs text-faint lg:inline-flex">
            <kbd
              v-for="key in ['Ctrl', '↵']"
              :key="key"
              class="rounded border border-b-2 border-border bg-surface px-1.5 font-mono text-2xs"
            >
              {{ key }}
            </kbd>
          </span>
          <Button type="submit" :disabled="!request.trim()" :loading="start.isLoading.value">
            {{ t('research.start') }}
          </Button>
        </span>
      </div>
    </Card>

    <section
      aria-labelledby="history"
      class="flex animate-rise flex-col gap-3 [animation-delay:100ms]"
    >
      <Alert v-if="tasks.error.value" variant="destructive">
        {{ errorMessage(tasks.error.value) }}
      </Alert>
      <Card pad="flush" v-if="history.length || !active.length">
        <CardHeader title-id="history">{{ t('research.history') }}</CardHeader>
        <TransitionGroup tag="ul" name="list">
          <li
            v-for="task in history"
            :key="task.thread_id"
            class="border-t border-hairline transition-colors duration-150 hover:bg-surface"
          >
            <RouterLink
              :to="{ name: 'task', params: { threadId: task.thread_id } }"
              class="group grid grid-cols-[auto_minmax(0,1fr)_1rem] items-center gap-x-3 gap-y-1.5 px-4 py-3 lg:grid-cols-[minmax(0,1fr)_11rem_13rem_7.5rem_1.5rem]"
            >
              <span class="truncate font-medium max-lg:col-span-2">
                {{ task.request_summary }}
              </span>
              <StatusBadge
                :tone="task.state.tone"
                :pulse="task.state.pulse"
                class="max-lg:row-start-2"
              >
                {{ task.state.label }}
              </StatusBadge>
              <!-- What the study returned out of sample, beside holding its symbol. -->
              <span class="flex items-baseline gap-2.5 figures text-small max-lg:row-start-2">
                <template v-if="task.test_return != null && task.hold_return != null">
                  <strong class="font-semibold" :class="signTone(task.test_return)">
                    {{ formatPercent(task.test_return, { signed: true }) }}
                  </strong>
                  <span class="text-faint">
                    {{ task.symbol }} {{ formatPercent(task.hold_return, { signed: true }) }}
                  </span>
                </template>
              </span>
              <span
                class="figures text-small text-muted-foreground max-lg:col-start-1 max-lg:row-start-3"
              >
                {{ formatUpdated(task.updated_at) }}
              </span>
              <ChevronRight
                class="size-4 text-faint transition-transform duration-150 group-hover:translate-x-0.5 group-hover:text-foreground max-lg:col-start-3 max-lg:row-span-3 max-lg:row-start-1"
              />
            </RouterLink>
          </li>
        </TransitionGroup>
        <ul v-if="!history.length && tasks.isPending.value" aria-hidden="true">
          <li
            v-for="row in 3"
            :key="row"
            class="grid grid-cols-[auto_minmax(0,1fr)_1rem] items-center gap-x-3 gap-y-1.5 border-t border-hairline px-4 py-3 lg:grid-cols-[minmax(0,1fr)_11rem_13rem_7.5rem_1.5rem]"
          >
            <Skeleton class="h-4 w-3/5 max-lg:col-span-2" />
            <Skeleton class="h-3.5 w-16 max-lg:row-start-2" />
            <Skeleton class="h-3.5 w-28 max-lg:row-start-2" />
            <Skeleton class="h-3.5 w-20 max-lg:col-start-1 max-lg:row-start-3" />
          </li>
        </ul>
        <EmptyState v-else-if="!history.length" class="border-t border-hairline">
          {{ t('research.empty') }}
        </EmptyState>
      </Card>
      <div v-if="paged" class="flex justify-end gap-1">
        <Button
          variant="outline"
          size="icon-sm"
          :aria-label="t('common.previous')"
          :disabled="offset === 0 || tasks.isLoading.value"
          @click="offset -= PAGE_SIZE"
        >
          <ChevronLeft />
        </Button>
        <Button
          variant="outline"
          size="icon-sm"
          :aria-label="t('common.next')"
          :disabled="rows.length < PAGE_SIZE || tasks.isLoading.value"
          @click="offset += PAGE_SIZE"
        >
          <ChevronRight />
        </Button>
      </div>
    </section>
  </PageFrame>
</template>
