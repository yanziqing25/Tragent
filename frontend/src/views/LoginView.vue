<script setup lang="ts">
import { computed, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useMutation } from '@pinia/colada'

import BrandMark from '@/components/BrandMark.vue'
import LanguageMenu from '@/components/LanguageMenu.vue'
import TextLink from '@/components/TextLink.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Field } from '@/components/ui/field'
import { Input, PasswordInput } from '@/components/ui/input'
import { t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { useAuthStore } from '@/stores/auth'

const auth = useAuthStore()
const route = useRoute()
const router = useRouter()
const username = ref('')
const password = ref('')
const registering = ref(false)
const title = computed(() => (registering.value ? t('login.register') : t('login.signIn')))

const enter = useMutation({
  mutation: () => {
    const start = registering.value ? auth.register : auth.signIn
    return start(username.value.trim(), password.value)
  },
  onSuccess: () => router.replace({ name: 'account' }),
})

const switchMode = () => {
  registering.value = !registering.value
  enter.reset()
}
</script>

<template>
  <main class="relative flex min-h-screen flex-col items-center gap-6 overflow-hidden px-6 py-24">
    <div class="absolute top-5 right-6 z-10"><LanguageMenu /></div>
    <div
      aria-hidden="true"
      class="absolute inset-0 bg-[radial-gradient(var(--color-input)_1px,transparent_1px)] [mask-image:radial-gradient(ellipse_60%_55%_at_50%_40%,#000,transparent_75%)] bg-size-[22px_22px]"
    />
    <div class="relative flex animate-rise items-center gap-2.5 text-lg font-semibold">
      <BrandMark class="size-6.5" />
      Tragent
    </div>

    <Card
      as="form"
      pad="hero"
      raised
      class="relative flex w-full max-w-90 animate-rise flex-col gap-4 [animation-delay:80ms]"
      @submit.prevent="enter.mutate()"
    >
      <h1 class="text-lg font-semibold">{{ title }}</h1>
      <Alert
        v-if="route.query.expired === '1' && !enter.error.value && !registering"
        role="status"
        variant="warning"
      >
        {{ t('login.expired') }}
      </Alert>
      <Alert v-if="enter.error.value" variant="destructive">
        {{ errorMessage(enter.error.value) }}
      </Alert>
      <Field :label="t('login.username')">
        <Input v-model="username" name="username" autocomplete="username" required />
      </Field>
      <Field :label="t('common.password')">
        <PasswordInput
          v-model="password"
          name="password"
          :autocomplete="registering ? 'new-password' : 'current-password'"
          required
        />
      </Field>
      <Button type="submit" size="lg" :loading="enter.isLoading.value">
        {{ title }}
      </Button>
      <TextLink tone="quiet" as="button" type="button" class="self-center" @click="switchMode">
        {{ registering ? t('login.signIn') : t('login.register') }}
      </TextLink>
    </Card>
  </main>
</template>
