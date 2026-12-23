<script setup lang="ts">
import { computed, defineAsyncComponent, ref, watch } from 'vue'
import { useRoute } from 'vue-router'
import { ArrowLeft } from '@lucide/vue'
import { useIntervalFn } from '@vueuse/core'

import type { ResumeResearchRequest } from '@/api/types'
import PageFrame from '@/components/PageFrame.vue'
import PageTitle from '@/components/PageTitle.vue'
import StatusBadge from '@/components/StatusBadge.vue'
import TextLink from '@/components/TextLink.vue'
import VerdictBanner from '@/components/report/VerdictBanner.vue'
import ActivityFeed from '@/components/task/ActivityFeed.vue'
import GoalForm from '@/components/task/GoalForm.vue'
import StudyPlan from '@/components/task/StudyPlan.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { formatClock } from '@/lib/formatters'
import { goalRows, goalSummary } from '@/lib/goal'
import { activityName, goalPending } from '@/lib/progress'
import type { Outcome } from '@/lib/report'
import { taskStatus } from '@/lib/status'
import { studyTitle } from '@/lib/strategy'
import { useLiveTask, useReport, useResumeResearch } from '@/queries/research'

const StrategyReport = defineAsyncComponent(() => import('@/components/report/StrategyReport.vue'))
const route = useRoute()
const threadId = computed(() => String(route.params.threadId))
const { task: query, latestEvent, streamError } = useLiveTask(threadId)
const resume = useResumeResearch(threadId)

const task = computed(() => query.data.value)
const status = computed(() => task.value && taskStatus(task.value))
const awaiting = computed(
  () =>
    task.value?.status === 'awaiting_clarification' ||
    task.value?.status === 'awaiting_confirmation',
)
const running = computed(() => task.value?.status === 'running')
const finished = computed(() => !!task.value && !awaiting.value && !running.value)
const report = useReport(threadId, () => !!task.value?.report_exists)

// What the user last sent, shown while a worker applies it to the goal.
const sent = ref<ResumeResearchRequest | null>(null)
const pending = computed(() =>
  task.value
    ? goalPending(task.value, sent.value, resume.isLoading.value, latestEvent.value)
    : null,
)
watch(pending, (value) => {
  if (!value) sent.value = null
})

const send = (body: ResumeResearchRequest) => {
  sent.value = body
  resume.mutate(body)
}

// Why a finished task has nothing selected; a selected one's report says how it did.
const outcome = computed<Outcome | null>(() => {
  const value = task.value
  if (!value || !finished.value || value.status === 'selected') return null
  const tone =
    value.status === 'critic_rejected' || value.status === 'failed' ? 'danger' : 'neutral'
  if (value.stop_reason) return { tone, title: t(`stopReasons.${value.stop_reason}`) }
  if (value.safe_error) return { tone, title: t(`taskErrors.${value.safe_error}`) }
  return { tone, title: t('task.goalRejected') }
})

const activity = computed(() =>
  task.value?.run_state === 'queued'
    ? t('task.pending.queued')
    : latestEvent.value
      ? activityName(latestEvent.value)
      : t('task.working'),
)
const rows = computed(() => (task.value ? goalRows(task.value) : []))

// When the Agents began, and for how long they have run, from the first thing they did.
const now = ref(Date.now())
useIntervalFn(() => (now.value = Date.now()), 30_000)
const started = computed(() => {
  const first = task.value?.activity[0]
  if (!first) return ''
  return t('study.feed.started', {
    time: formatClock(first.at),
    minutes: Math.max(Math.round((now.value - Date.parse(first.at)) / 60_000), 0),
  })
})
</script>

<template>
  <PageFrame>
    <Alert v-if="query.error.value" variant="destructive">
      {{ errorMessage(query.error.value) }}
    </Alert>

    <template v-if="task && status">
      <header class="flex animate-rise flex-col gap-2.5">
        <TextLink tone="quiet" as-child>
          <RouterLink :to="{ name: 'research' }">
            <ArrowLeft /> {{ t('task.allResearch') }}
          </RouterLink>
        </TextLink>
        <div class="flex flex-wrap items-center gap-3">
          <PageTitle>{{ studyTitle(task.goal) }}</PageTitle>
          <StatusBadge :tone="status.tone" :pulse="status.pulse" size="md">
            {{ status.label }}
          </StatusBadge>
          <span v-if="running && started" class="figures text-small text-faint">
            {{ started }}
          </span>
          <Button
            v-if="running && task.can_resume"
            size="sm"
            @click="send({})"
            :loading="resume.isLoading.value"
          >
            {{ t('task.resume') }}
          </Button>
        </div>
        <template v-if="finished && task.goal">
          <p class="max-w-190 text-prose">{{ task.goal.objective }}</p>
          <p class="figures text-small text-faint">{{ goalSummary(task.goal) }}</p>
        </template>
      </header>

      <Alert v-if="streamError" variant="warning">
        {{ t('task.streamStopped', { error: errorMessage(streamError) }) }}
      </Alert>
      <Alert v-if="resume.error.value" variant="destructive">
        {{ errorMessage(resume.error.value) }}
      </Alert>

      <div
        v-if="awaiting || running"
        class="flex animate-rise flex-wrap items-start gap-6 [animation-delay:60ms]"
      >
        <GoalForm
          v-if="awaiting"
          :task="task"
          :pending="pending"
          :sent="sent"
          class="min-w-0 flex-[999_1_560px]"
          @send="send"
        />
        <ActivityFeed
          v-else
          :items="task.activity"
          :now="task.run_state ? activity : null"
          :daily="task.goal?.bar_interval !== '1m'"
          class="min-w-0 flex-[999_1_560px]"
        />
        <!-- The plan stays beside the goal and then the activity, so approving keeps it in place. -->
        <aside v-if="task.goal" class="flex min-w-0 flex-[1_1_280px] flex-col gap-4">
          <StudyPlan
            :goal="task.goal"
            :progress="task.progress"
            :live="task.run_state === 'running'"
          />
          <Card
            as="section"
            v-if="running"
            :aria-label="t('progress.goal')"
            class="flex flex-col gap-3"
          >
            <p>{{ task.goal.objective }}</p>
            <dl
              class="grid grid-cols-[104px_minmax(0,1fr)] gap-y-1.5 border-t border-hairline pt-3 text-small"
            >
              <template v-for="row in rows" :key="row.label">
                <dt class="text-faint">{{ row.label }}</dt>
                <dd class="figures">{{ row.value }}</dd>
              </template>
            </dl>
          </Card>
        </aside>
      </div>

      <template v-else-if="task.report_exists">
        <Alert v-if="report.error.value" variant="destructive">
          {{ errorMessage(report.error.value) }}
        </Alert>
        <div
          v-else-if="!report.data.value"
          aria-busy="true"
          class="flex animate-fade flex-col gap-4"
        >
          <Card pad="hero" raised class="flex flex-col gap-4">
            <Skeleton class="h-5 w-full max-w-90" />
            <Skeleton class="h-3.5 w-48" />
            <div class="flex flex-wrap items-end gap-x-10 gap-y-4">
              <Skeleton class="h-10 w-44 rounded-lg sm:h-11" />
              <div class="flex min-w-0 flex-[1_1_260px] flex-col gap-2.5">
                <Skeleton class="h-2 rounded-full" />
                <Skeleton class="h-2 w-4/5 rounded-full" />
                <Skeleton class="h-2 w-3/5 rounded-full" />
              </div>
            </div>
          </Card>
          <Card>
            <Skeleton class="h-55 rounded-lg" />
          </Card>
        </div>
        <StrategyReport
          v-else
          :report="report.data.value"
          :thread-id="threadId"
          :outcome="outcome"
        />
      </template>
      <VerdictBanner
        v-else-if="outcome"
        v-bind="outcome"
        class="animate-rise [animation-delay:60ms]"
      />
    </template>
  </PageFrame>
</template>
