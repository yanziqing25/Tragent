<script setup lang="ts">
import { ref } from 'vue'
import { Eye, EyeOff } from '@lucide/vue'

import { t } from '@/i18n'
import Input from './Input.vue'

// Attributes such as name and autocomplete belong on the input, not the wrapper.
defineOptions({ inheritAttrs: false })

const model = defineModel<string>({ default: '' })
const shown = ref(false)
</script>

<template>
  <div class="relative">
    <Input v-model="model" v-bind="$attrs" :type="shown ? 'text' : 'password'" class="pr-11" />
    <button
      type="button"
      class="absolute top-0.5 right-0.5 inline-flex size-9 cursor-pointer items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:-outline-offset-2"
      :aria-label="shown ? t('common.hidePassword') : t('common.showPassword')"
      :aria-pressed="shown"
      @click="shown = !shown"
    >
      <EyeOff v-if="shown" class="size-4" />
      <Eye v-else class="size-4" />
    </button>
  </div>
</template>
