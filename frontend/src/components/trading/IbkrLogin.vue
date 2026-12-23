<script setup lang="ts">
import { ref } from 'vue'

import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardTitle } from '@/components/ui/card'
import { Field } from '@/components/ui/field'
import { Input, PasswordInput } from '@/components/ui/input'
import { t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { useLinkAccount } from '@/queries/trading'

/** Links an IBKR paper account by its login, or changes the login of the linked one. */
const props = defineProps<{ linkedUsername: string | null }>()
const emit = defineEmits<{ saved: []; cancel: []; unlink: [] }>()

const link = useLinkAccount()
const username = ref(props.linkedUsername ?? '')
const password = ref('')

const submit = async () => {
  try {
    await link.mutateAsync({ username: username.value.trim(), password: password.value })
  } catch {
    return
  }
  emit('saved')
}
</script>

<template>
  <Card as="form" class="flex max-w-100 animate-rise flex-col gap-4" @submit.prevent="submit">
    <div class="flex flex-col gap-1">
      <CardTitle>
        {{ linkedUsername ? t('account.changeTitle') : t('account.linkTitle') }}
      </CardTitle>
      <p class="text-small text-muted-foreground">{{ t('account.linkHint') }}</p>
    </div>
    <Alert v-if="link.error.value" variant="destructive">
      {{ errorMessage(link.error.value) }}
    </Alert>
    <Field :label="t('account.paperUsername')">
      <Input
        v-model="username"
        name="ibkr-username"
        autocomplete="off"
        required
        :disabled="link.isLoading.value"
      />
    </Field>
    <Field :label="t('common.password')">
      <PasswordInput
        v-model="password"
        name="ibkr-password"
        autocomplete="new-password"
        required
        :disabled="link.isLoading.value"
      />
    </Field>
    <div class="flex flex-wrap items-center justify-end gap-2">
      <template v-if="linkedUsername">
        <Button
          variant="danger"
          class="mr-auto px-3"
          type="button"
          :disabled="link.isLoading.value"
          @click="emit('unlink')"
        >
          {{ t('account.unlink') }}
        </Button>
        <Button
          variant="ghost"
          type="button"
          :disabled="link.isLoading.value"
          @click="emit('cancel')"
        >
          {{ t('common.cancel') }}
        </Button>
      </template>
      <Button type="submit" :loading="link.isLoading.value">
        {{ link.isLoading.value ? t('account.loggingIn') : t('account.save') }}
      </Button>
    </div>
  </Card>
</template>
