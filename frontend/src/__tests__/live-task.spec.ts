import { describe, expect, it, vi } from 'vitest'
import { createApp, defineComponent, h, nextTick } from 'vue'
import { createPinia } from 'pinia'
import { PiniaColada } from '@pinia/colada'

import { watchTaskEvents } from '@/api/client'
import type { TaskStreamEvent } from '@/api/types'
import { useLiveTask } from '@/queries/research'
import { taskView } from './fixtures'

const stream = vi.hoisted(() => ({
  emit: (() => {}) as (event: TaskStreamEvent) => void,
  finish: () => {},
}))

vi.mock('@/api/client', () => ({
  api: { GET: vi.fn() },
  unwrap: async () => taskView({ run_state: 'queued' }),
  watchTaskEvents: vi.fn(
    (_id: string, _signal: AbortSignal, onEvent: (event: TaskStreamEvent) => void) =>
      new Promise<void>((resolve) => {
        stream.emit = onEvent
        stream.finish = resolve
      }),
  ),
}))

const flush = async () => {
  for (let i = 0; i < 5; i += 1) await nextTick()
  await new Promise((resolve) => setTimeout(resolve))
}

describe('useLiveTask', () => {
  it('follows the stream while the task runs and stops when the result says it is idle', async () => {
    let live!: ReturnType<typeof useLiveTask>
    const app = createApp(
      defineComponent({
        setup() {
          live = useLiveTask('task-1')
          return () => h('div')
        },
      }),
    )
    app.use(createPinia()).use(PiniaColada).mount(document.createElement('div'))
    await flush()

    expect(watchTaskEvents).toHaveBeenCalledWith(
      'task-1',
      expect.any(AbortSignal),
      expect.any(Function),
    )
    stream.emit({
      type: 'agent',
      data: {
        source: 'research_agent',
        tool_name: 'run_training_backtest',
        activity: null,
        progress: {
          active_agent: 'research',
          critic_round: 0,
          round: 1,
          round_returns: [],
          completed_steps: ['market_data'],
          tested: 2,
          sent_back: 0,
          lock_request: null,
        },
      },
    })
    await flush()
    expect(live.latestEvent.value?.tool_name).toBe('run_training_backtest')
    expect(live.task.data.value?.progress?.tested).toBe(2)

    stream.emit({ type: 'result', data: taskView({ status: 'selected', run_state: null }) })
    stream.finish()
    await flush()
    expect(live.task.data.value?.status).toBe('selected')
    expect(live.task.data.value?.run_state).toBeNull()
    expect(watchTaskEvents).toHaveBeenCalledTimes(1)
    app.unmount()
  })
})
