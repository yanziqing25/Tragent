import { createRouter, createWebHistory, type RouteLocationNormalized } from 'vue-router'

import { pinia } from '@/stores'
import { useAuthStore } from '@/stores/auth'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/account' },
    { path: '/login', name: 'login', component: () => import('@/views/LoginView.vue') },
    {
      path: '/account',
      name: 'account',
      component: () => import('@/views/BrokerAccountView.vue'),
    },
    {
      path: '/strategies',
      name: 'strategies',
      component: () => import('@/views/StrategiesView.vue'),
    },
    {
      path: '/research',
      name: 'research',
      component: () => import('@/views/ResearchListView.vue'),
    },
    {
      // A thread id is a UUID4, so any other id falls through to the not-found page.
      path: '/research/:threadId([0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})',
      name: 'task',
      component: () => import('@/views/TaskView.vue'),
    },
    {
      path: '/diagnostics',
      name: 'diagnostics',
      component: () => import('@/views/DiagnosticsView.vue'),
    },
    {
      path: '/:pathMatch(.*)*',
      name: 'not-found',
      component: () => import('@/views/NotFoundView.vue'),
    },
  ],
})

export const authGuard = async (to: Pick<RouteLocationNormalized, 'name'>) => {
  const auth = useAuthStore(pinia)
  // Every page but the login needs a session. A new tab has no token of its own, but the browser
  // may still hold the session's cookie.
  if (to.name !== 'login' && !auth.isAuthenticated && !(await auth.renew())) {
    return { name: 'login' }
  }
  if (to.name === 'login' && auth.isAuthenticated) return { name: 'account' }
  return true
}

router.beforeEach(authGuard)
// Each page opens at its top.
router.afterEach(() => window.scrollTo({ top: 0 }))

export default router
