<script setup lang="ts">
import ConfirmDialog from '@/components/ConfirmDialog.vue'
import { Alert } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { t } from '@/i18n'

const open = defineModel<boolean>('open', { required: true })
defineProps<{ broker: string; username: string; connected: boolean; pending: boolean }>()
defineEmits<{ confirm: [] }>()
</script>

<template>
  <!-- Unlinking waits for IBKR to confirm its cancellations, so the dialog stays until it ends. -->
  <ConfirmDialog
    v-model:open="open"
    :title="t('account.unlinkTitle', { username })"
    :cancel="t('common.cancel')"
    :busy="pending"
    class="max-w-110"
  >
    {{
      broker === 'ibkr'
        ? t(connected ? 'account.unlinkBody' : 'account.unlinkBodyOffline')
        : t(broker === 'futu' ? 'brokers.unlinkFutu' : 'brokers.unlinkSchwab')
    }}
    <template v-if="broker === 'ibkr' && !connected" #note>
      <Alert variant="warning">{{ t('account.unlinkOfflineWarning') }}</Alert>
    </template>
    <template #actions>
      <Button variant="destructive" @click="$emit('confirm')" :loading="pending">
        {{ t('account.unlink') }}
      </Button>
    </template>
  </ConfirmDialog>
</template>
