<script setup lang="ts">
import CardTitle from './CardTitle.vue'

/** A flush card's top row: its title, and whatever acts on the card beside it. */
defineProps<{ titleId?: string }>()
</script>

<template>
  <div class="flex flex-wrap items-center gap-2 px-4 pt-4 pb-3">
    <CardTitle :id="titleId" class="flex-1"><slot /></CardTitle>
    <slot name="actions" />
  </div>
</template>
