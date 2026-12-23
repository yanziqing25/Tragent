<script setup lang="ts">
import { computed, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { TooltipProvider } from 'reka-ui'
import { LogOut, Moon, Sun } from '@lucide/vue'

import BrandMark from '@/components/BrandMark.vue'
import HoverLabel from '@/components/HoverLabel.vue'
import LanguageMenu from '@/components/LanguageMenu.vue'
import StatusBar from '@/components/StatusBar.vue'
import { Button } from '@/components/ui/button'
import { t } from '@/i18n'
import { useTheme } from '@/lib/theme'
import { useAuthorizationEndsSoon } from '@/queries/trading'
import { useAuthStore } from '@/stores/auth'

const auth = useAuthStore()
const route = useRoute()
const router = useRouter()
const { isDark, toggle } = useTheme()
const authorizationEndsSoon = useAuthorizationEndsSoon()

const showHeader = computed(() => route.name !== 'login')
const nav = computed(
  () =>
    [
      { key: 'account', to: { name: 'account' }, active: route.name === 'account' },
      { key: 'strategies', to: { name: 'strategies' }, active: route.name === 'strategies' },
      { key: 'research', to: { name: 'research' }, active: route.path.startsWith('/research') },
      { key: 'diagnostics', to: { name: 'diagnostics' }, active: route.name === 'diagnostics' },
    ] as const,
)

watch(
  () => auth.isAuthenticated,
  (signedIn) => {
    if (!signedIn && route.name !== 'login') {
      // Ending the document also discards this user's queries, streams and pending mutations.
      window.location.replace(
        router.resolve({
          name: 'login',
          query: auth.sessionExpired ? { expired: '1' } : {},
        }).href,
      )
    }
  },
)
</script>

<template>
  <!-- One provider, so every hover hint shares its delay and opens straight after another. -->
  <TooltipProvider :delay-duration="150">
    <header
      v-if="showHeader"
      class="sticky top-0 z-40 border-b border-border bg-background/85 backdrop-blur-md"
    >
      <div
        class="mx-auto flex max-w-(--container-app) flex-wrap items-center gap-x-0.5 px-4 sm:px-6 lg:h-14 lg:flex-nowrap lg:gap-x-6"
      >
        <RouterLink
          :to="{ name: 'account' }"
          class="flex h-13 items-center gap-2 pr-1.5 text-md font-semibold lg:h-auto lg:pr-0"
        >
          <BrandMark class="size-5" />
          <span class="max-lg:sr-only">Tragent</span>
        </RouterLink>
        <nav
          aria-label="Main"
          class="order-last flex w-full max-sm:text-small sm:gap-1 lg:order-none lg:w-auto lg:flex-1 lg:gap-5 lg:self-stretch"
        >
          <RouterLink
            v-for="item in nav"
            :key="item.key"
            :to="item.to"
            :aria-current="item.active ? 'page' : undefined"
            class="-mb-px flex h-10 flex-auto basis-0 items-center justify-center border-b-2 whitespace-nowrap transition-colors duration-150 hover:text-foreground sm:px-1 lg:h-auto lg:flex-none lg:basis-auto lg:px-0.5"
            :class="
              item.active
                ? 'border-brand font-medium text-foreground'
                : 'border-transparent text-muted-foreground'
            "
          >
            <span class="relative">
              {{ t(`app.nav.${item.key}`) }}
              <span
                v-if="item.key === 'account' && authorizationEndsSoon && !item.active"
                class="absolute -top-0.5 -right-2 size-1.5 animate-fade rounded-full bg-warning"
                ><span class="sr-only">{{ t('brokers.reauthorize') }}</span></span
              >
            </span>
          </RouterLink>
        </nav>
        <div class="min-w-0 flex-1 overflow-hidden lg:flex-none">
          <StatusBar />
        </div>
        <span aria-hidden="true" class="hidden h-5 w-px bg-border lg:block" />
        <div class="-mr-2 flex items-center gap-0.5 lg:gap-1">
          <LanguageMenu />
          <Button variant="ghost" class="group h-10 gap-0 px-3 lg:h-9 lg:px-2.5" @click="toggle()">
            <Sun v-if="isDark" />
            <Moon v-else />
            <HoverLabel>{{ isDark ? t('app.lightTheme') : t('app.darkTheme') }}</HoverLabel>
          </Button>
          <Button
            variant="ghost"
            class="group h-10 gap-0 px-3 lg:h-9 lg:px-2.5"
            @click="auth.signOut()"
          >
            <LogOut />
            <HoverLabel>{{ t('app.signOut') }}</HoverLabel>
          </Button>
        </div>
      </div>
    </header>

    <RouterView v-slot="{ Component }">
      <Transition
        mode="out-in"
        enter-active-class="transition duration-200 ease-out"
        enter-from-class="opacity-0"
        leave-active-class="transition duration-150 ease-in"
        leave-to-class="opacity-0"
      >
        <component :is="Component" :key="route.path" />
      </Transition>
    </RouterView>
  </TooltipProvider>
</template>
