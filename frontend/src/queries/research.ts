import { onScopeDispose, ref, toValue, watch, type MaybeRefOrGetter } from 'vue'
import { useMutation, useQuery, useQueryCache } from '@pinia/colada'

import { api, ApiError, unwrap, watchTaskEvents } from '@/api/client'
import type { AgentEvent, ResearchTaskView, ResumeResearchRequest } from '@/api/types'
import { statusKey } from '@/queries/status'

export const PAGE_SIZE = 20

const researchKeys = {
  list: (offset: number) => ['research', 'list', offset],
  unfinished: ['research', 'unfinished'],
  task: (threadId: string) => ['research', 'task', threadId],
  report: (threadId: string) => ['research', 'report', threadId],
}

export const useTaskList = (offset: MaybeRefOrGetter<number>) =>
  useQuery({
    key: () => researchKeys.list(toValue(offset)),
    query: ({ signal }) =>
      unwrap(
        api.GET('/api/research', {
          params: { query: { limit: PAGE_SIZE, offset: toValue(offset) } },
          signal,
        }),
      ),
    // Keep the current page on screen while the next one loads.
    placeholderData: (previous) => previous,
  })

/** Every task still waiting on the user or running, wherever it falls in the history. */
export const useUnfinishedTasks = () =>
  useQuery({
    key: researchKeys.unfinished,
    query: ({ signal }) => unwrap(api.GET('/api/research/unfinished', { signal })),
  })

// The task lists, after a task starts or a decision on one reaches the worker.
const invalidateLists = (cache: ReturnType<typeof useQueryCache>) => {
  void cache.invalidateQueries({ key: ['research', 'list'] })
  void cache.invalidateQueries({ key: researchKeys.unfinished })
}

const useTask = (threadId: MaybeRefOrGetter<string>) =>
  useQuery({
    key: () => researchKeys.task(toValue(threadId)),
    query: ({ signal }) =>
      unwrap(
        api.GET('/api/research/{thread_id}', {
          params: { path: { thread_id: toValue(threadId) } },
          signal,
        }),
      ),
  })

/** A finished task's report, loaded once the task has one. */
export const useReport = (threadId: MaybeRefOrGetter<string>, enabled: () => boolean) =>
  useQuery({
    key: () => researchKeys.report(toValue(threadId)),
    enabled,
    query: ({ signal }) =>
      unwrap(
        api.GET('/api/research/{thread_id}/report', {
          params: { path: { thread_id: toValue(threadId) } },
          signal,
        }),
      ),
  })

export const useStartResearch = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: (request: string) => unwrap(api.POST('/api/research', { body: { request } })),
    onSuccess: (task) => {
      cache.setQueryData(researchKeys.task(task.thread_id), task)
      invalidateLists(cache)
      void cache.invalidateQueries({ key: statusKey })
    },
  })
}

export const useResumeResearch = (threadId: MaybeRefOrGetter<string>) => {
  const cache = useQueryCache()
  return useMutation({
    mutation: (body: ResumeResearchRequest) =>
      unwrap(
        api.POST('/api/research/{thread_id}/resume', {
          params: { path: { thread_id: toValue(threadId) } },
          body,
        }),
      ),
    onSuccess: (task) => {
      cache.setQueryData(researchKeys.task(task.thread_id), task)
      invalidateLists(cache)
    },
  })
}

/** A task view kept live from its event stream while a worker has it queued or running. */
export const useLiveTask = (threadId: MaybeRefOrGetter<string>) => {
  const cache = useQueryCache()
  const task = useTask(threadId)
  const latestEvent = ref<AgentEvent | null>(null)
  // The cause, worded where it is shown so it follows the language.
  const streamError = ref<unknown>(null)
  let controller: AbortController | null = null

  const stop = () => {
    controller?.abort()
    controller = null
  }

  const follow = async (id: string) => {
    const current = new AbortController()
    controller = current
    streamError.value = null
    const key = researchKeys.task(id)
    try {
      await watchTaskEvents(id, current.signal, (event) => {
        if (event.type === 'agent') {
          latestEvent.value = event.data
          const { progress, activity } = event.data
          // Progress comes from research, so a goal the page still shows as waiting was confirmed.
          if (progress) {
            cache.setQueryData<ResearchTaskView | undefined>(key, (view) =>
              view
                ? {
                    ...view,
                    status: 'running',
                    progress,
                    activity: activity ? [...view.activity, activity] : view.activity,
                  }
                : view,
            )
          }
        } else if (event.type === 'result') {
          // The run reached a pause or an end, which the lists and the header count show too.
          cache.setQueryData(key, event.data)
          invalidateLists(cache)
          void cache.invalidateQueries({ key: statusKey })
        } else {
          throw new ApiError(0, event.data.detail.code, event.data.detail.params)
        }
      })
    } catch (cause) {
      if (!current.signal.aborted) streamError.value = cause
    } finally {
      if (controller === current) controller = null
    }
  }

  watch(
    () => [toValue(threadId), task.data.value?.run_state] as const,
    ([id, runState], previous) => {
      if (previous && previous[0] !== id) {
        stop()
        latestEvent.value = null
      }
      // The server closes the stream once the run ends; a new run opens a new one.
      if (runState && !controller) void follow(id)
    },
    { immediate: true },
  )
  onScopeDispose(stop)

  return { task, latestEvent, streamError }
}
