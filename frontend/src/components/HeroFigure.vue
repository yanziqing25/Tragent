<script setup lang="ts">
import type { HTMLAttributes } from 'vue'

/** The figure a page leads with, under its name; the slot holds the figures that go with it. */
defineProps<{ label: string; value: string; tone?: HTMLAttributes['class'] }>()
</script>

<template>
  <dl class="flex min-w-0 flex-[999_1_420px] flex-col gap-1">
    <dt class="text-small text-muted-foreground">{{ label }}</dt>
    <dd
      class="figures text-hero leading-tight font-semibold tracking-tight [overflow-wrap:anywhere] sm:text-hero-lg"
      :class="tone"
    >
      {{ value }}
    </dd>
    <slot />
  </dl>
</template>
