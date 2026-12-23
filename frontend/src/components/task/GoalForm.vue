<script setup lang="ts">
import { computed, nextTick, ref, useTemplateRef, watch } from 'vue'
import { ArrowRight } from '@lucide/vue'

import type { ResearchTaskView, ResumeResearchRequest } from '@/api/types'
import LiveBanner from '@/components/task/LiveBanner.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardFooter } from '@/components/ui/card'
import { Textarea } from '@/components/ui/textarea'
import { t } from '@/i18n'
import { goalIssue, goalRows } from '@/lib/goal'

const MAX_ANSWER = 1000

/** The parsed goal, waiting for an answer, an approval, or a rejection. */
const props = defineProps<{
  task: ResearchTaskView
  /** What a worker is doing with the decision this page sent, or null while it waits here. */
  pending: string | null
  sent: ResumeResearchRequest | null
}>()
const emit = defineEmits<{ send: [body: ResumeResearchRequest] }>()

const answer = ref('')
const rows = computed(() => goalRows(props.task))
const stated = computed(() => rows.value.filter((row) => row.state !== 'default'))
const defaults = computed(() => rows.value.filter((row) => row.state === 'default'))
const issue = computed(() => goalIssue(props.task))
const confirming = computed(() => props.task.status === 'awaiting_confirmation')
const placeholder = computed(() =>
  props.task.missing_goal_fields.includes('start_date')
    ? t('clarification.periodExample')
    : t('task.answerPlaceholder'),
)

// A goal to confirm offers the answer box on request; a question shows it at once.
const changing = ref(false)
const writing = computed(() => !confirming.value || changing.value)
const box = useTemplateRef<InstanceType<typeof Textarea>>('box')
const change = async () => {
  changing.value = true
  await nextTick()
  box.value?.$el.focus()
}
const cancel = () => {
  changing.value = false
  answer.value = ''
}

// The answer leaves the box once a worker has it; a send that failed keeps it to try again.
watch(
  () => props.task.run_state,
  (state) => {
    if (state) cancel()
  },
)

const sendAnswer = () => {
  const text = answer.value.trim()
  if (text) emit('send', { answer: text })
}
</script>

<template>
  <Card as="section" pad="flush" raised>
    <div
      class="flex flex-col gap-4 px-5 pt-5 pb-4 transition-opacity duration-200"
      :class="pending && 'opacity-50'"
    >
      <p class="max-w-184 text-lg font-medium tracking-tight">{{ task.goal?.objective }}</p>

      <Alert v-if="task.safe_error" variant="warning">
        {{ t(`taskErrors.${task.safe_error}`) }}
      </Alert>
      <Alert v-if="issue" variant="warning">{{ issue }}</Alert>

      <dl
        class="-mx-3 grid grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] gap-1 sm:grid-cols-[repeat(auto-fill,minmax(13rem,1fr))]"
      >
        <div
          v-for="row in stated"
          :key="row.label"
          class="flex min-w-0 flex-col gap-0.5 rounded-lg px-3 py-2.5"
          :class="
            row.state === 'missing' &&
            'bg-warning-soft/40 outline-1 -outline-offset-1 outline-warning outline-dashed'
          "
        >
          <dt class="text-xs text-faint">{{ row.label }}</dt>
          <dd :class="row.state === 'missing' ? 'text-warning-ink' : 'figures text-md font-medium'">
            {{ row.value }}
          </dd>
        </div>
      </dl>
      <div v-if="defaults.length" class="flex flex-col gap-1 border-t border-hairline pt-3">
        <span class="text-xs text-faint">{{ t('task.default') }}</span>
        <dl
          class="-mx-3 grid grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] gap-1 sm:grid-cols-[repeat(auto-fill,minmax(13rem,1fr))]"
        >
          <div
            v-for="row in defaults"
            :key="row.label"
            class="flex min-w-0 flex-col gap-0.5 px-3 py-1.5"
          >
            <dt class="text-xs text-faint">{{ row.label }}</dt>
            <dd class="figures text-muted-foreground">{{ row.value }}</dd>
          </div>
        </dl>
      </div>
    </div>

    <CardFooter>
      <template v-if="pending">
        <p
          v-if="sent?.answer"
          class="animate-fade rounded-lg border border-hairline bg-card px-3.5 py-2.5"
        >
          {{ sent.answer }}
        </p>
        <LiveBanner :title="pending" class="animate-fade" />
      </template>
      <template v-else>
        <Textarea
          v-if="writing"
          ref="box"
          v-model="answer"
          :rows="2"
          :maxlength="MAX_ANSWER"
          class="min-h-18 animate-fade bg-card"
          :aria-label="t('task.yourAnswer')"
          :placeholder="placeholder"
          @keydown.enter.ctrl.prevent="sendAnswer"
          @keydown.enter.meta.prevent="sendAnswer"
        />
        <div class="flex flex-wrap items-center gap-2">
          <template v-if="writing">
            <Button :disabled="!answer.trim()" @click="sendAnswer">
              {{ t('task.sendAnswer') }}
            </Button>
            <Button v-if="confirming" variant="ghost" @click="cancel">
              {{ t('common.cancel') }}
            </Button>
          </template>
          <template v-else>
            <Button @click="emit('send', { action: 'approve' })">
              {{ t('task.approve') }} <ArrowRight />
            </Button>
            <Button variant="outline" @click="change">{{ t('task.change') }}</Button>
          </template>
          <span class="flex-1" />
          <Button variant="danger" @click="emit('send', { action: 'reject' })">
            {{ t('task.reject') }}
          </Button>
        </div>
      </template>
    </CardFooter>
  </Card>
</template>
