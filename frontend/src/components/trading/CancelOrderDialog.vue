<script setup lang="ts">
import type { Order } from '@/api/types'
import ConfirmDialog from '@/components/ConfirmDialog.vue'
import OrderSummary from '@/components/trading/OrderSummary.vue'
import { Button } from '@/components/ui/button'
import { t } from '@/i18n'

const open = defineModel<boolean>('open', { required: true })
defineProps<{ order: Order | undefined; currency: string }>()
const emit = defineEmits<{ confirm: [order: Order] }>()

const confirm = (order: Order) => {
  open.value = false
  emit('confirm', order)
}
</script>

<template>
  <ConfirmDialog v-model:open="open" :title="t('orders.cancelTitle')" :cancel="t('orders.keep')">
    <OrderSummary v-if="order" :order="order" :currency="currency" />
    <template #actions>
      <Button v-if="order" variant="destructive" @click="confirm(order)">
        {{ t('orders.cancelConfirm') }}
      </Button>
    </template>
  </ConfirmDialog>
</template>
