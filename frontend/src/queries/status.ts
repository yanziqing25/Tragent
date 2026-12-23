import { useMutation, useQuery } from '@pinia/colada'

import { api, unwrap } from '@/api/client'
import { useAuthStore } from '@/stores/auth'

export const statusKey = ['status']

/** The market, the Gateway, and running studies, kept current for the header. */
export const useStatus = () => {
  const auth = useAuthStore()
  return useQuery({
    key: statusKey,
    query: ({ signal }) => unwrap(api.GET('/api/status', { signal })),
    // On a reload the header is up before the session is renewed.
    enabled: () => auth.isAuthenticated,
  })
}

/** Check every service the application needs, on request. */
export const useDiagnostics = () => useMutation({ mutation: () => unwrap(api.POST('/api/doctor')) })
