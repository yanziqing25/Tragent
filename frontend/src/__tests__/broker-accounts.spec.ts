import { createApp, h, nextTick, ref } from 'vue'
import { createPinia } from 'pinia'
import { PiniaColada } from '@pinia/colada'
import { TooltipProvider } from 'reka-ui'
import { expect, it, vi } from 'vitest'
import { createMemoryHistory, createRouter } from 'vue-router'

import DeployForm from '@/components/report/DeployForm.vue'
import LinkBroker from '@/components/trading/LinkBroker.vue'
import OrderTicket from '@/components/trading/OrderTicket.vue'
import { t } from '@/i18n'
import { useAuthStore } from '@/stores/auth'

const input = (root: HTMLElement, name: string, value: string) => {
  const field = root.querySelector<HTMLInputElement>(`input[name="${name}"]`)!
  field.value = value
  field.dispatchEvent(new Event('input'))
}

it('keeps overnight orders on IBKR and blocks the Futu ticket until the regular session', async () => {
  const root = document.createElement('div')
  const broker = ref<'ibkr' | 'futu'>('ibkr')
  vi.stubGlobal('fetch', async () => Response.json({ session: 'overnight' }))
  const app = createApp(() =>
    h(OrderTicket, { broker: broker.value, accountId: broker.value === 'ibkr' ? 7 : 8 }),
  )
  app.use(createPinia()).use(PiniaColada)
  useAuthStore().token = 'token'
  try {
    app.mount(root)
    input(root, 'symbol', 'SPY')
    input(root, 'quantity', '1')
    const submit = root.querySelector<HTMLButtonElement>('button[type="submit"]')!
    await vi.waitFor(() =>
      expect(submit.textContent.trim()).toBe(t('ticket.buyAtOpen', { symbol: 'SPY' })),
    )
    expect(submit.disabled).toBe(false)
    broker.value = 'futu'
    await nextTick()
    expect(submit.disabled).toBe(true)
    expect(root.textContent).toContain(t('notices.futu_hours'))
    expect(submit.textContent.trim()).toBe(t('ticket.buy', { symbol: 'SPY' }))
  } finally {
    app.unmount()
    vi.unstubAllGlobals()
  }
})

it('filters unsupported deployments and submits the account shown at confirmation', async () => {
  const root = document.createElement('div')
  const minute = ref(true)
  let body: unknown
  vi.stubGlobal('fetch', async (request: Request) => {
    if (request.method === 'POST') {
      body = await request.json()
      return Response.json({})
    }
    if (request.url.endsWith('/accounts'))
      return Response.json([
        { id: 7, broker: 'ibkr', name: 'paper' },
        { id: 8, broker: 'futu', name: '99997777' },
      ])
    return Response.json({ deployments: [], futu_run_at: '2026-12-21T14:30:00Z' })
  })
  const app = createApp(() =>
    h(TooltipProvider, () =>
      h(DeployForm, {
        name: 'RSI',
        threadId: 'test',
        shorts: false,
        minute: minute.value,
      }),
    ),
  )
  app.component('RouterLink', { template: '<a><slot /></a>' })
  app.use(createPinia()).use(PiniaColada)
  useAuthStore().token = 'token'
  try {
    app.mount(root)
    const button = (label: string) =>
      [...root.querySelectorAll('button')].find((b) => b.textContent.trim() === label)
    await vi.waitFor(() => expect(root.textContent).toContain('IBKR'))
    expect(button(t('brokers.names.futu'))).toBeUndefined()
    minute.value = false
    await nextTick()
    button(t('brokers.names.futu'))!.click()
    input(root, 'capital', '1000')
    await nextTick()
    root.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true }))
    await nextTick()
    expect(root.textContent).toContain('99997777')
    button(t('deploy.confirmButton'))!.click()
    await vi.waitFor(() =>
      expect(body).toEqual({ thread_id: 'test', capital: 1000, broker_account_id: 8 }),
    )
  } finally {
    app.unmount()
    vi.unstubAllGlobals()
  }
})

it('links the account chosen after Futu sends the user back', async () => {
  const root = document.createElement('div')
  const sent: { url: string; body: unknown }[] = []
  vi.stubGlobal('fetch', async (request: Request) => {
    sent.push({ url: new URL(request.url).pathname, body: await request.json().catch(() => null) })
    if (request.url.endsWith('/callback'))
      return Response.json([
        { name: 'US Margin Account [Paper Trading]', number: '1001' },
        { name: 'US Margin Account [Paper Trading]', number: '1002' },
      ])
    return new Response(null, { status: 204 })
  })
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [{ path: '/account', component: { render: () => null } }],
  })
  await router.push('/account?state=futu.abc&code=one-time')
  const linked = vi.fn()
  const app = createApp(() => h(LinkBroker, { broker: 'futu', expired: null, onLinked: linked }))
  app.use(createPinia()).use(PiniaColada).use(router)
  try {
    app.mount(root)
    await vi.waitFor(() => expect(root.textContent).toContain('1002'))
    expect(sent[0]).toEqual({
      url: '/api/trading/futu/callback',
      body: { state: 'futu.abc', code: 'one-time' },
    })
    expect(router.currentRoute.value.query).toEqual({})
    root.querySelectorAll<HTMLButtonElement>('button[role="radio"]')[1].click()
    await nextTick()
    const button = (label: string) =>
      [...root.querySelectorAll('button')].find((b) => b.textContent.trim() === label)!
    button(t('brokers.linkChoice')).click()
    await vi.waitFor(() => expect(linked).toHaveBeenCalled())
    expect(sent.at(-1)).toEqual({
      url: '/api/trading/futu/account',
      body: { state: 'futu.abc', index: 1 },
    })
  } finally {
    app.unmount()
    vi.unstubAllGlobals()
  }
})

it('leaves a state another broker began alone', async () => {
  const root = document.createElement('div')
  const fetch = vi.fn()
  vi.stubGlobal('fetch', fetch)
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [{ path: '/account', component: { render: () => null } }],
  })
  await router.push('/account?state=schwab.abc&code=one-time')
  const app = createApp(() => h(LinkBroker, { broker: 'futu', expired: null }))
  app.use(createPinia()).use(PiniaColada).use(router)
  try {
    app.mount(root)
    await nextTick()
    expect(fetch).not.toHaveBeenCalled()
    expect(root.textContent).toContain(t('brokers.authorize', { broker: t('brokers.names.futu') }))
  } finally {
    app.unmount()
    vi.unstubAllGlobals()
  }
})

it('asks to authorize again when the user turned the authorization down', async () => {
  const root = document.createElement('div')
  const fetch = vi.fn()
  vi.stubGlobal('fetch', fetch)
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [{ path: '/account', component: { render: () => null } }],
  })
  await router.push('/account?state=futu.abc&error=access_denied')
  const app = createApp(() => h(LinkBroker, { broker: 'futu', expired: null }))
  app.use(createPinia()).use(PiniaColada).use(router)
  try {
    app.mount(root)
    await vi.waitFor(() => expect(router.currentRoute.value.query).toEqual({}))
    expect(fetch).not.toHaveBeenCalled()
    expect(root.textContent).toContain(t('notices.futu_authorize'))
  } finally {
    app.unmount()
    vi.unstubAllGlobals()
  }
})
