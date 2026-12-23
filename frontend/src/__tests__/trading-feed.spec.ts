import { createApp, h, ref } from 'vue'
import { createPinia, setActivePinia } from 'pinia'
import { PiniaColada } from '@pinia/colada'
import { describe, expect, it, vi } from 'vitest'

import type { AccountView, BrokerName, Order } from '@/api/types'
import { applySnapshot, mergeOrder, useBrokerAccount, useTradingFeed } from '@/queries/trading'
import { useAuthStore } from '@/stores/auth'

const order = (id: number, status: Order['status'], updatedAt: string): Order => ({
  id,
  user_id: 5,
  client_order_id: '00000000-0000-4000-8000-000000000000',
  symbol: 'AAPL',
  side: 'buy',
  order_type: 'market',
  quantity: 10,
  limit_price: null,
  status,
  filled_quantity: 0,
  avg_fill_price: null,
  broker_order_id: null,
  broker_account_id: 12,
  error: null,
  deployment_id: null,
  created_at: '2026-10-23T15:00:00Z',
  updated_at: updatedAt,
})

describe('order list merging', () => {
  it('adds new orders first and keeps the newer version of a known one', () => {
    const working = order(1, 'submitted', '2026-10-23T15:00:02Z')

    const placed = mergeOrder([], order(1, 'pending_submit', '2026-10-23T15:00:00Z'))
    const updated = mergeOrder(placed, working)
    const lateResponse = mergeOrder(updated, order(1, 'pending_submit', '2026-10-23T15:00:00Z'))
    const another = mergeOrder(lateResponse, order(2, 'pending_submit', '2026-10-23T15:00:03Z'))

    expect(updated).toEqual([working])
    expect(lateResponse).toEqual([working])
    expect(another.map((item) => item.id)).toEqual([2, 1])
  })
})

describe('account snapshots', () => {
  it('replace balances and positions and show the Gateway connected', () => {
    const account: AccountView = {
      username: 'paper',
      broker: 'ibkr',
      broker_account_id: 12,
      connection: { connected: false, error: { code: 'broker_not_running', params: {} } },
      balances: null,
      positions: [],
      priced_at: null,
      synced_at: null,
      authorized_until: null,
      activity: null,
    }
    const snapshot = {
      broker: 'ibkr' as const,
      broker_account_id: 12,
      balances: {
        account_id: 'DU1',
        currency: 'USD',
        net_liquidation: 1000,
        cash: 900,
        buying_power: 4000,
        available_funds: 900,
        daily_pnl: 12,
      },
      positions: [
        {
          symbol: 'AAPL',
          quantity: 1,
          average_cost: 95,
          market_price: 100,
          market_value: 100,
          unrealized_pnl: 5,
        },
      ],
      priced_at: '2026-10-23T16:58:00Z',
      synced_at: '2026-10-23T17:00:00Z',
    }

    expect(applySnapshot(account, snapshot)).toEqual({
      username: 'paper',
      activity: null,
      connection: { connected: true, error: null },
      authorized_until: null,
      ...snapshot,
    })

    expect(applySnapshot(account, { ...snapshot, broker: 'futu', broker_account_id: 13 })).toBe(
      account,
    )

    // A Gateway without IBKR's market data still sends snapshots, which do not bring it back.
    const connection = {
      connected: true,
      error: { code: 'market_data_not_connected', params: {} },
    }
    expect(applySnapshot({ ...account, connection }, snapshot).connection).toEqual(connection)
  })
})

it('loads an account whose snapshots arrived before its tab was opened', async () => {
  const root = document.createElement('div')
  const broker = ref<BrokerName>('ibkr')
  const sockets: WebSocket[] = []
  vi.stubGlobal(
    'WebSocket',
    class {
      constructor() {
        sockets.push(this as unknown as WebSocket)
      }
      close() {}
    },
  )
  vi.stubGlobal('fetch', async (request: Request) =>
    request.url.endsWith('broker=futu')
      ? Response.json({ username: '99997777', broker: 'futu', broker_account_id: 13 })
      : Response.json({ detail: { code: 'account_not_linked', params: {} } }, { status: 404 }),
  )
  const pinia = createPinia()
  setActivePinia(pinia)
  useAuthStore().token = 'token'
  const app = createApp({
    setup: () => {
      useTradingFeed()
      const account = useBrokerAccount(broker)
      return () => h('p', account.status.value + ':' + account.data.value?.username)
    },
  })
  app.use(pinia).use(PiniaColada)
  try {
    app.mount(root)
    await vi.waitFor(() => expect(root.textContent).toBe('success:undefined'))
    const data = JSON.stringify({
      type: 'account',
      data: { broker: 'futu', broker_account_id: 13 },
    })
    sockets[0].onmessage!(new MessageEvent('message', { data }))
    broker.value = 'futu'
    await vi.waitFor(() => expect(root.textContent).toBe('success:99997777'))
  } finally {
    app.unmount()
    vi.unstubAllGlobals()
  }
})
