import { computed, ref } from 'vue'
import { defineStore } from 'pinia'

import { api, unwrap } from '@/api/client'

/**
 * The page's session: a short-lived bearer token held only in memory, where no other script can
 * read it from storage, renewed through the refresh token the server keeps in an httpOnly cookie.
 * A reload or a new tab starts without it and renews it from the cookie.
 */
export const useAuthStore = defineStore('auth', () => {
  const token = ref<string | null>(null)
  const sessionExpired = ref(false)
  const isAuthenticated = computed(() => token.value !== null)
  let refreshing: Promise<boolean> | null = null

  const start = (accessToken: string) => {
    token.value = accessToken
    sessionExpired.value = false
  }

  const signIn = async (username: string, password: string) => {
    const { access_token } = await unwrap(
      api.POST('/api/auth/login', { body: { username, password } }),
    )
    start(access_token)
  }

  const register = async (username: string, password: string) => {
    const { access_token } = await unwrap(
      api.POST('/api/auth/register', { body: { username, password } }),
    )
    start(access_token)
  }

  const signOut = async () => {
    // A renewal replaces the cookie. Log out with the last cookie the server issued.
    await refreshing
    try {
      await api.POST('/api/auth/logout')
    } finally {
      sessionExpired.value = false
      token.value = null
    }
  }

  /** Called by the API client when the server rejects the token and it cannot be renewed. */
  const expire = () => {
    token.value = null
    sessionExpired.value = true
  }

  /**
   * Trade the refresh cookie for an access token once, however many callers are waiting on it.
   * A tab opened while the browser holds a live cookie starts signed in this way.
   */
  const renew = () => {
    refreshing ??= unwrap(api.POST('/api/auth/refresh'))
      .then(({ access_token }) => {
        start(access_token)
        return true
      })
      .catch(() => false)
      .finally(() => {
        refreshing = null
      })
    return refreshing
  }

  /** Renew a token the API rejected; failing that, the session has ended. */
  const refresh = async () => {
    if (await renew()) return true
    expire()
    return false
  }

  return {
    token,
    sessionExpired,
    isAuthenticated,
    signIn,
    register,
    signOut,
    expire,
    renew,
    refresh,
  }
})
