import { computed, ref, toValue, type MaybeRefOrGetter } from 'vue'
import { useMutation, useQuery, useQueryCache } from '@pinia/colada'
import { useIntervalFn, useWebSocket } from '@vueuse/core'

import { api, API_ORIGIN, ApiError, unwrap } from '@/api/client'
import type {
  AccountSnapshot,
  AccountView,
  BrokerCredentials,
  BrokerName,
  Order,
  OrderRequest,
  TradingMessage,
} from '@/api/types'
import { endsSoon } from '@/lib/authorization'
import { statusKey } from '@/queries/status'
import { useAuthStore } from '@/stores/auth'

// Balances and positions arrive over the WebSocket; polling only notices a dropped Gateway,
// which sends nothing.
const POLL_MS = 30_000
const accountKey = ['trading', 'account']
const ordersKey = ['trading', 'orders']
const deploymentsKey = ['trading', 'deployments']
const historyKey = ['trading', 'history']

export const usePaperAccounts = () => {
  const auth = useAuthStore()
  return useQuery({
    key: [...accountKey, 'paper'],
    query: ({ signal }) => unwrap(api.GET('/api/trading/accounts', { signal })),
    enabled: () => auth.isAuthenticated,
  })
}

/** Whether an authorization Tragent holds at a broker ends soon, for the header's reminder. */
export const useAuthorizationEndsSoon = () => {
  const accounts = usePaperAccounts()
  return computed(() => (accounts.data.value ?? []).some((a) => endsSoon(a.authorized_until)))
}

export const useBrokerAccount = (broker: MaybeRefOrGetter<BrokerName>) => {
  const account = useQuery({
    key: () => [...accountKey, toValue(broker)],
    query: ({ signal }) =>
      unwrap(
        api.GET('/api/trading/account', { params: { query: { broker: toValue(broker) } }, signal }),
      ).catch((cause) => {
        if (cause instanceof ApiError && cause.status === 404) return null
        throw cause
      }),
  })
  useIntervalFn(() => {
    if (toValue(broker) !== 'schwab') void account.refetch()
  }, POLL_MS)
  return account
}

/** Log in to IBKR with a paper login, and save it. */
export const useLinkAccount = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: (body: BrokerCredentials) => unwrap(api.PUT('/api/trading/account', { body })),
    onSuccess: () => {
      void cache.invalidateQueries({ key: statusKey })
      return cache.invalidateQueries({ key: accountKey })
    },
  })
}

/** The brokers whose account is linked on their own site. */
export type AuthorizedBroker = Exclude<BrokerName, 'ibkr'>

/** Send the user to a broker's site to authorize Tragent; it sends them back to the account page. */
export const useAuthorize = () =>
  useMutation({
    mutation: async (broker: AuthorizedBroker) => {
      location.assign(
        await unwrap(api.POST('/api/trading/{broker}/authorize', { params: { path: { broker } } })),
      )
      // It never settles, so the button waits until the browser has left the page.
      return new Promise<never>(() => {})
    },
  })

/** Trade the code a broker sent the user back with for the accounts they can link. */
export const useAuthorizedAccounts = () =>
  useMutation({
    mutation: ({ broker, ...body }: { broker: AuthorizedBroker; state: string; code: string }) =>
      unwrap(api.POST('/api/trading/{broker}/callback', { params: { path: { broker } }, body })),
  })

export const useLinkAuthorizedAccount = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: ({ broker, ...body }: { broker: AuthorizedBroker; state: string; index: number }) =>
      unwrap(api.PUT('/api/trading/{broker}/account', { params: { path: { broker } }, body })),
    onSuccess: () => cache.invalidateQueries({ key: accountKey }),
  })
}

export const useUnlinkAccount = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: (broker: BrokerName) =>
      unwrap(api.DELETE('/api/trading/account', { params: { query: { broker } } })),
    onSuccess: (_, broker) => {
      cache.setQueryData([...accountKey, broker], null)
      void cache.invalidateQueries({ key: [...accountKey, 'paper'] })
      void cache.invalidateQueries({ key: historyKey })
      void cache.invalidateQueries({ key: ordersKey })
      void cache.invalidateQueries({ key: deploymentsKey })
      void cache.invalidateQueries({ key: statusKey })
    },
  })
}

export const useReconnectAccount = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: () => unwrap(api.POST('/api/trading/account/reconnect')),
    onSettled: () => {
      void cache.invalidateQueries({ key: statusKey })
      return cache.invalidateQueries({ key: accountKey })
    },
  })
}

const PAGE_ROWS = 50

/** A list that grows by a page at a time; `more` says whether older rows are left to load. */
const useLazyList = <T>(
  key: string[],
  fetchRows: (limit: number, signal: AbortSignal) => Promise<T[]>,
) => {
  const limit = ref(PAGE_ROWS)
  const list = useQuery({ key, query: ({ signal }) => fetchRows(limit.value, signal) })
  const loaded = computed(() => list.data.value?.length ?? 0)
  const more = computed(() => loaded.value >= limit.value)
  const load = async () => {
    limit.value = loaded.value + PAGE_ROWS
    await list.refetch()
  }
  return { ...list, more, load }
}

export const useOrders = (account: AccountView) =>
  useLazyList([...ordersKey, String(account.broker_account_id)], (limit, signal) =>
    unwrap(
      api.GET('/api/trading/orders', {
        params: { query: { limit, broker: account.broker } },
        signal,
      }),
    ),
  )

/** Place an order; a retry with the same request is matched to the order it already made. */
export const usePlaceOrder = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: (body: OrderRequest) => unwrap(api.POST('/api/trading/orders', { body })),
    onSuccess: (order) => upsertOrder(cache, order),
  })
}

export const useCancelOrder = () =>
  useMutation({
    mutation: (orderId: number) =>
      unwrap(
        api.DELETE('/api/trading/orders/{order_id}', { params: { path: { order_id: orderId } } }),
      ),
  })

/** Keep orders, balances, and positions current from the server's WebSocket. */
export const useTradingFeed = () => {
  const auth = useAuthStore()
  const cache = useQueryCache()
  const url = computed(() =>
    auth.token
      ? `${API_ORIGIN.replace(/^http/, 'ws')}/api/trading/ws?token=${encodeURIComponent(auth.token)}`
      : undefined,
  )
  useWebSocket(url, {
    autoReconnect: { delay: 3000 },
    // Changes made while disconnected arrive with the refetched data.
    onConnected: () => {
      void cache.invalidateQueries({ key: ordersKey })
      void cache.invalidateQueries({ key: accountKey })
    },
    onMessage: (_socket, event) => {
      const message = JSON.parse(event.data) as TradingMessage
      if (message.type === 'order') {
        upsertOrder(cache, message.data)
        // A fill joins the history, and a strategy's shares and P&L change with its orders.
        if (message.data.filled_quantity > 0) void cache.invalidateQueries({ key: historyKey })
        if (message.data.deployment_id !== null) {
          void cache.invalidateQueries({ key: deploymentsKey })
        }
      } else {
        updateLoaded<AccountView>(cache, [...accountKey, message.data.broker], (account) =>
          applySnapshot(account, message.data),
        )
      }
    },
  })
}

/** A snapshot comes only from a connected Gateway, so it also shows the account connected; whether
 *  the Gateway has its market data is not in it. */
export const applySnapshot = (account: AccountView, snapshot: AccountSnapshot): AccountView =>
  account.broker_account_id !== snapshot.broker_account_id
    ? account
    : {
        ...account,
        ...snapshot,
        connection: account.connection.connected
          ? account.connection
          : { connected: true, error: null },
      }

// A placed order's response can arrive after the event of its next change, so the newer one wins.
export const mergeOrder = (orders: Order[], order: Order): Order[] =>
  orders.some((known) => known.id === order.id)
    ? orders.map((known) =>
        known.id === order.id && order.updated_at >= known.updated_at ? order : known,
      )
    : [order, ...orders]

const upsertOrder = (cache: ReturnType<typeof useQueryCache>, order: Order) =>
  updateLoaded<Order[]>(cache, [...ordersKey, String(order.broker_account_id)], (orders) =>
    mergeOrder(orders, order),
  )

/** Setting a key nobody has loaded yet would mark it loaded and empty, and it would not be fetched. */
const updateLoaded = <T>(
  cache: ReturnType<typeof useQueryCache>,
  key: string[],
  change: (data: T) => T,
) => {
  const data = cache.getQueryData<T | null>(key)
  if (data) cache.setQueryData(key, change(data))
}

export const useDeployments = () =>
  useQuery({
    key: deploymentsKey,
    query: ({ signal }) => unwrap(api.GET('/api/trading/deployments', { signal })),
  })

export const useDeploymentRuns = (deploymentId: MaybeRefOrGetter<number>) =>
  useQuery({
    key: () => [...deploymentsKey, toValue(deploymentId), 'runs'],
    query: ({ signal }) =>
      unwrap(
        api.GET('/api/trading/deployments/{deployment_id}/runs', {
          params: { path: { deployment_id: toValue(deploymentId) } },
          signal,
        }),
      ),
  })

export const useDeploy = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: (body: { thread_id: string; capital: number; broker_account_id: number }) =>
      unwrap(api.POST('/api/trading/deployments', { body })),
    onSuccess: () => cache.invalidateQueries({ key: deploymentsKey }),
  })
}

/** Stopping keeps the shares a deployment holds, unless it closes them too. */
export type DeploymentAction = 'pause' | 'resume' | 'stop' | 'stop-and-close'

export const useDeploymentAction = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: ({ id, action }: { id: number; action: DeploymentAction }) => {
      const params = { path: { deployment_id: id } }
      if (action === 'pause')
        return unwrap(api.POST('/api/trading/deployments/{deployment_id}/pause', { params }))
      if (action === 'resume')
        return unwrap(api.POST('/api/trading/deployments/{deployment_id}/resume', { params }))
      return unwrap(
        api.POST('/api/trading/deployments/{deployment_id}/stop', {
          params,
          body: { close_positions: action === 'stop-and-close' },
        }),
      )
    },
    onSettled: () => cache.invalidateQueries({ key: deploymentsKey }),
  })
}

/** Pause every active deployment and cancel the orders they have working. */
export const usePauseAll = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: () => unwrap(api.POST('/api/trading/deployments/pause-all')),
    onSuccess: () => cache.invalidateQueries({ key: deploymentsKey }),
  })
}

/** Cap what all deployments buy in a trading day; null clears the cap. */
export const useBuyLimit = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: (limit: number | null) =>
      unwrap(api.PUT('/api/trading/buy-limit', { body: { limit } })),
    onSuccess: () => cache.invalidateQueries({ key: deploymentsKey }),
  })
}

export const useTradeHistory = (account: AccountView) =>
  useLazyList([...historyKey, String(account.broker_account_id)], (limit, signal) =>
    unwrap(
      api.GET('/api/trading/history', {
        params: { query: { limit, broker: account.broker } },
        signal,
      }),
    ),
  )

export const useStatements = (account: AccountView) =>
  useQuery({
    enabled: account.broker === 'ibkr',
    key: [...historyKey, 'statements', String(account.broker_account_id)],
    query: ({ signal }) => unwrap(api.GET('/api/trading/statements', { signal })),
  })

/** Bring in the account's recent trades that Tragent did not place. */
export const useSyncHistory = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: () => unwrap(api.POST('/api/trading/history/sync')),
    onSuccess: () => cache.invalidateQueries({ key: historyKey }),
  })
}

/** Upload an IBKR Activity Statement CSV; its new trades join the history. */
export const useUploadStatement = () => {
  const cache = useQueryCache()
  return useMutation({
    mutation: (file: File) =>
      unwrap(
        api.POST('/api/trading/statements', {
          body: { file: file as unknown as string },
          bodySerializer: ({ file }) => {
            const form = new FormData()
            form.append('file', file)
            return form
          },
        }),
      ),
    onSuccess: () => cache.invalidateQueries({ key: historyKey }),
  })
}

/** Save a file the API returned through the browser's download. */
const save = (file: Blob, name: string) => {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(file)
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href))
}

export const useExportHistory = (broker: BrokerName) =>
  useMutation({
    mutation: async () =>
      save(
        await unwrap(
          api.GET('/api/trading/history.csv', { params: { query: { broker } }, parseAs: 'blob' }),
        ),
        `trades-${new Date().toISOString().slice(0, 10)}.csv`,
      ),
  })

/** Download a statement from the short-lived object-store link the API hands out. */
export const useDownloadStatement = () =>
  useMutation({
    mutation: async (statementId: number) => {
      const { url } = await unwrap(
        api.GET('/api/trading/statements/{statement_id}/download', {
          params: { path: { statement_id: statementId } },
        }),
      )
      location.assign(url)
    },
  })
