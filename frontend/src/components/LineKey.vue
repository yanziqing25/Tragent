<script setup lang="ts">
/** The stroke of a chart's line, set before the line's name. */
defineProps<{ color: string; dashed?: boolean }>()
</script>

<template>
  <span
    aria-hidden="true"
    class="w-3.5 shrink-0 border-t-2"
    :class="dashed && 'border-dashed'"
    :style="{ borderColor: color }"
  />
</template>
