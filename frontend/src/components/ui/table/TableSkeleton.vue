<script setup lang="ts">
import { Skeleton } from '@/components/ui/skeleton'
import TableCell from './TableCell.vue'
import TableRow from './TableRow.vue'

defineProps<{ columns: number; wide?: number }>()
</script>

<template>
  <TableRow
    v-for="row in 3"
    :key="row"
    aria-hidden="true"
    class="hover:bg-transparent max-lg:grid-cols-3"
  >
    <TableCell v-for="cell in columns" :key="cell">
      <Skeleton class="h-3.5" :class="cell === (wide ?? 1) ? 'w-24' : 'w-16'" />
    </TableCell>
  </TableRow>
</template>
