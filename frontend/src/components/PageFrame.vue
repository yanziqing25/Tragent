<script setup lang="ts">
import PageTitle from '@/components/PageTitle.vue'

/** A page under the app's header: its title and the title's actions, then its sections. */
defineProps<{ title?: string }>()
</script>

<template>
  <main class="mx-auto flex max-w-(--container-app) flex-col gap-6 px-4 pt-10 pb-16 sm:px-6">
    <div v-if="title" class="flex animate-rise flex-wrap items-center gap-3">
      <PageTitle class="flex-1">{{ title }}</PageTitle>
      <slot name="actions" />
    </div>
    <slot />
  </main>
</template>
