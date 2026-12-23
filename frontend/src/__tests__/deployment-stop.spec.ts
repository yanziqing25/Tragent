import { createApp, h } from 'vue'
import { createPinia } from 'pinia'
import { PiniaColada } from '@pinia/colada'
import { TooltipProvider } from 'reka-ui'
import { expect, it, vi } from 'vitest'

import { t } from '@/i18n'
import StrategiesView from '@/views/StrategiesView.vue'

const listing = (status: string, shares: number) => ({
  next_run_at: '2026-12-14T13:00:00Z',
  daily_buy_limit: null,
  bought_today: 0,
  working_orders: 1,
  deployments: [
    {
      id: 7,
      thread_id: 'test',
      status,
      policy: { symbol: 'SPY', bar_interval: '1m', strategy: { name: 'RSI' } },
      shares,
      capital: 10000,
      equity: null,
      replay_equity: null,
      equity_curve: [],
      replay_curve: [],
      last_session: null,
    },
  ],
})

const mountStrategies = () => {
  const root = document.createElement('div')
  const app = createApp(() => h(TooltipProvider, () => h(StrategiesView)))
  app.component('RouterLink', { template: '<a><slot /></a>' })
  app.use(createPinia()).use(PiniaColada)
  app.mount(root)
  const button = (label: string) =>
    [...root.querySelectorAll('button')].find((b) => b.textContent.trim() === label)
  return { app, root, button }
}

it('requests a final close even when flat and refreshes the paused deployment on a conflict', async () => {
  let body: unknown
  vi.stubGlobal('fetch', async (request: Request) => {
    if (request.method === 'POST') {
      body = await request.json()
      return Response.json(
        { detail: { code: 'deployment_orders_working', params: {} } },
        { status: 409 },
      )
    }
    return Response.json(listing(body ? 'paused' : 'active', 0))
  })
  const { app, root, button } = mountStrategies()
  try {
    await vi.waitFor(() => expect(button(t('strategies.stop'))).toBeDefined())
    button(t('strategies.stop'))!.click()
    await vi.waitFor(() => expect(button(t('strategies.resume'))).toBeDefined())
    expect(body).toEqual({ close_positions: true })
    expect(root.textContent).toContain(t('notices.deployment_orders_working'))
  } finally {
    app.unmount()
    vi.unstubAllGlobals()
  }
})

it('keeps the stop choice waiting until the list shows the deployment stopped', async () => {
  const close = t('strategies.closeShares', { n: '3' })
  let stopped = false
  let answer!: () => void
  vi.stubGlobal('fetch', async (request: Request) => {
    if (request.method === 'POST') {
      await new Promise<void>((resolve) => (answer = resolve))
      stopped = true
      return Response.json(listing('stopped', 0).deployments[0])
    }
    return Response.json(listing(stopped ? 'stopped' : 'active', stopped ? 0 : 3))
  })
  const { app, button } = mountStrategies()
  try {
    await vi.waitFor(() => expect(button(t('strategies.stop'))).toBeDefined())
    button(t('strategies.stop'))!.click()
    await vi.waitFor(() => expect(button(close)).toBeDefined())
    button(close)!.click()
    await vi.waitFor(() => expect(button(close)!.disabled).toBe(true))
    expect(button(t('common.cancel'))!.disabled).toBe(true)
    await vi.waitFor(() => expect(answer).toBeDefined())
    answer()
    await vi.waitFor(() => expect(button(close)).toBeUndefined())
    expect(button(t('strategies.stop'))).toBeUndefined()
  } finally {
    app.unmount()
    vi.unstubAllGlobals()
  }
})
