<script setup lang="ts">
import { CollapsibleContent } from 'reka-ui'
</script>

<template>
  <!-- Whatever folds away slides open and shut the same way. -->
  <CollapsibleContent
    class="overflow-hidden data-[state=closed]:animate-close data-[state=open]:animate-open"
  >
    <slot />
  </CollapsibleContent>
</template>
