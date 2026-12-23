<script setup lang="ts">
import { computed } from 'vue'

import type { ReportCandidate } from '@/api/types'
import { t } from '@/i18n'
import { ruleSides } from '@/lib/strategy'

// The entry and exit conditions of each side a rule trades, as formulas.
const props = defineProps<{ rule: NonNullable<ReportCandidate['rule']> }>()

const sides = computed(() => ruleSides(props.rule))
</script>

<template>
  <div class="grid grid-cols-[repeat(auto-fit,minmax(min(100%,300px),1fr))] gap-x-8 gap-y-4">
    <div v-for="side in sides" :key="side.side" class="flex flex-col gap-1.5">
      <span class="text-small font-medium">{{ t(`report.rule.${side.side}`) }}</span>
      <dl class="grid grid-cols-[auto_minmax(0,1fr)] items-baseline gap-x-3 gap-y-1.5 text-small">
        <dt class="text-muted-foreground">{{ t('report.rule.enter') }}</dt>
        <dd>
          <code class="font-mono text-code wrap-anywhere">{{ side.enter }}</code>
        </dd>
        <dt class="text-muted-foreground">{{ t('report.rule.exit') }}</dt>
        <dd>
          <code class="font-mono text-code wrap-anywhere">{{ side.exit }}</code>
        </dd>
      </dl>
    </div>
  </div>
</template>
