import type { Middleware } from 'openapi-fetch'

import { pinia } from '@/stores'
import { useAuthStore } from '@/stores/auth'
import { api } from './client'

// Unsent copies of authorized requests, since fetch consumes a request's body.
const retries = new WeakMap<Request, Request>()

/** Attach the session token, and renew it once and retry when the API rejects it. */
const session: Middleware = {
  onRequest({ request, schemaPath }) {
    // The auth routes use the refresh cookie, not the access token.
    const token = useAuthStore(pinia).token
    if (!token || schemaPath.startsWith('/api/auth/')) return request
    request.headers.set('Authorization', `Bearer ${token}`)
    retries.set(request, request.clone())
    return request
  },
  async onResponse({ request, response }) {
    const retry = retries.get(request)
    if (response.status !== 401 || !retry) return response
    const auth = useAuthStore(pinia)
    if (!(await auth.refresh())) return response
    retry.headers.set('Authorization', `Bearer ${auth.token}`)
    return fetch(retry)
  },
}

export const installSession = () => api.use(session)
