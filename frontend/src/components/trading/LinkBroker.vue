<script setup lang="ts">
import { computed, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ArrowUpRight, Check } from '@lucide/vue'
import { RadioGroupIndicator, RadioGroupItem, RadioGroupRoot } from 'reka-ui'

import type { Notice } from '@/api/types'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardTitle } from '@/components/ui/card'
import { t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { noticeText } from '@/lib/notices'
import {
  useAuthorize,
  useAuthorizedAccounts,
  useLinkAuthorizedAccount,
  type AuthorizedBroker,
} from '@/queries/trading'

/** Links an account by authorizing Tragent on the broker's own site, then choosing the account. */
const props = defineProps<{ broker: AuthorizedBroker; expired: Notice | null }>()
const emit = defineEmits<{ linked: [] }>()

const authorize = useAuthorize()
const accounts = useAuthorizedAccounts()
const link = useLinkAuthorizedAccount()

// The broker sends the user back here with the state this broker's authorization began with, and
// with no code when the user turned it down.
const { query } = useRoute()
const state = String(query.state ?? '')
const code = String(query.code ?? '')
const returned = state.startsWith(`${props.broker}.`)
if (returned) {
  void useRouter().replace({ query: {} })
  if (code) accounts.mutate({ broker: props.broker, state, code })
}

const choices = computed(() => accounts.data.value ?? [])
const picked = ref('0')

const choose = async () => {
  try {
    await link.mutateAsync({ broker: props.broker, state, index: Number(picked.value) })
  } catch {
    return
  }
  emit('linked')
}

const cancel = () => {
  accounts.reset()
  link.reset()
}

const failure = computed(() => {
  const error = authorize.error.value ?? accounts.error.value ?? link.error.value
  if (error) return errorMessage(error)
  if (accounts.data.value && !choices.value.length)
    return t(props.broker === 'futu' ? 'brokers.noPaper' : 'notices.schwab_authorize')
  if (returned && !code) return t(`notices.${props.broker}_authorize`)
  return props.expired ? noticeText(props.expired) : null
})

const name = computed(() => t(`brokers.names.${props.broker}`))
const current = computed(() => (choices.value.length ? 1 : 0))
const steps = computed(() => [
  {
    text: t('brokers.signIn', { broker: name.value }),
    note: props.broker === 'futu' ? t('brokers.liveAccount') : null,
  },
  { text: t(`brokers.choose.${props.broker}`), note: null },
])
</script>

<template>
  <Card class="flex max-w-100 animate-rise flex-col gap-4">
    <CardTitle>
      {{
        expired ? t('brokers.authorizeAgain', { broker: name }) : t(`brokers.linkTitle.${broker}`)
      }}
    </CardTitle>
    <Alert v-if="failure" variant="destructive">{{ failure }}</Alert>
    <ol class="flex flex-col gap-3.5">
      <li v-for="(step, i) in steps" :key="i" class="flex items-start gap-3">
        <span
          class="flex size-5.5 shrink-0 items-center justify-center rounded-full text-xs font-semibold transition-colors duration-300"
          :class="
            i < current
              ? 'bg-success-soft text-success-ink'
              : i === current
                ? 'bg-brand-soft text-brand-ink'
                : 'bg-muted text-faint'
          "
        >
          <Check v-if="i < current" class="size-3" :stroke-width="3" />
          <template v-else>{{ i + 1 }}</template>
        </span>
        <span class="flex flex-col gap-0.5 pt-px">
          <span
            class="font-medium transition-colors duration-300"
            :class="i === current ? 'text-foreground' : 'text-muted-foreground'"
          >
            {{ step.text }}
          </span>
          <span v-if="step.note" class="text-small text-faint">{{ step.note }}</span>
        </span>
      </li>
    </ol>
    <RadioGroupRoot
      v-if="choices.length"
      v-model="picked"
      :aria-label="t(`brokers.choose.${broker}`)"
      class="flex animate-rise flex-col gap-2"
    >
      <RadioGroupItem
        v-for="(choice, i) in choices"
        :key="choice.number"
        :value="String(i)"
        class="flex cursor-pointer items-center gap-3 rounded-lg border border-border bg-background px-3 py-2.5 text-left transition-[border-color,box-shadow] duration-150 hover:border-input data-[state=checked]:border-brand data-[state=checked]:ring-3 data-[state=checked]:ring-brand-soft"
      >
        <span class="flex size-4 shrink-0 rounded-full border border-input">
          <RadioGroupIndicator class="size-full rounded-full border-5 border-brand" />
        </span>
        <span class="flex min-w-0 flex-col gap-0.5">
          <span v-if="choice.name" class="font-medium">{{ choice.name }}</span>
          <span class="font-mono text-small text-muted-foreground">{{ choice.number }}</span>
        </span>
      </RadioGroupItem>
    </RadioGroupRoot>
    <p v-else-if="!expired" class="text-small text-faint">{{ t(`brokers.expiry.${broker}`) }}</p>
    <div class="flex justify-end gap-2">
      <template v-if="choices.length">
        <Button variant="ghost" :disabled="link.isLoading.value" @click="cancel">
          {{ t('common.cancel') }}
        </Button>
        <Button :loading="link.isLoading.value" @click="choose">
          {{ t('brokers.linkChoice') }}
        </Button>
      </template>
      <Button
        v-else
        :loading="authorize.isLoading.value || accounts.isLoading.value"
        @click="authorize.mutate(broker)"
      >
        {{ t('brokers.authorize', { broker: name }) }}
        <ArrowUpRight />
      </Button>
    </div>
  </Card>
</template>
