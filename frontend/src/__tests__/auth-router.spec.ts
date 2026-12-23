import { createApp } from 'vue'
import { PiniaColada } from '@pinia/colada'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useStatus } from '@/queries/status'
import { authGuard } from '@/router'
import { pinia } from '@/stores'
import { useAuthStore } from '@/stores/auth'

describe('session authentication and route guard', () => {
  beforeEach(async () => {
    sessionStorage.clear()
    localStorage.clear()
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(JSON.stringify({ access_token: 'session-token', token_type: 'bearer' }), {
            headers: { 'Content-Type': 'application/json' },
          }),
      ),
    )
    // Signing out tells the server, so it runs once fetch is stubbed.
    await useAuthStore(pinia).signOut()
  })
  afterEach(() => vi.unstubAllGlobals())

  it('keeps the token in memory only and protects signed-in routes', async () => {
    const auth = useAuthStore(pinia)
    await auth.signIn('researcher', 'correct-password')

    expect(auth.token).toBe('session-token')
    expect([...Object.values(sessionStorage), ...Object.values(localStorage)]).not.toContain(
      'session-token',
    )
    expect(await authGuard({ name: 'research' })).toBe(true)
    expect(await authGuard({ name: 'login' })).toEqual({ name: 'account' })

    await auth.signOut()
    expect(auth.token).toBeNull()
  })

  it('starts a new tab signed in from a live refresh cookie, else at the login page', async () => {
    const auth = useAuthStore(pinia)
    expect(await authGuard({ name: 'task' })).toBe(true)
    expect(auth.token).toBe('session-token')

    await auth.signOut()
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => Response.json({ detail: { code: 'session_ended' } }, { status: 401 })),
    )
    expect(await authGuard({ name: 'task' })).toEqual({ name: 'login' })
    expect(auth.sessionExpired).toBe(false)
  })

  it('asks for the header status as soon as a reloaded page has its session back', async () => {
    const asked = () =>
      vi.mocked(fetch).mock.calls.map(([request]) => new URL((request as Request).url).pathname)
    const app = createApp({ setup: () => (useStatus(), () => null) })
    app.use(pinia).use(PiniaColada).mount(document.createElement('div'))
    expect(asked()).not.toContain('/api/status')

    await useAuthStore(pinia).renew()
    await vi.waitFor(() => expect(asked()).toContain('/api/status'))
    app.unmount()
  })
})
