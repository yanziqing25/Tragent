<script setup lang="ts">
import {
  DropdownMenuContent,
  DropdownMenuItemIndicator,
  DropdownMenuPortal,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuRoot,
  DropdownMenuTrigger,
  type AcceptableValue,
} from 'reka-ui'
import { Check, ChevronDown, Languages } from '@lucide/vue'

import HoverLabel from '@/components/HoverLabel.vue'
import { Button } from '@/components/ui/button'
import { LANGUAGES, locale, t, type Language } from '@/i18n'

const choose = (code: AcceptableValue) => {
  locale.value = code as Language
}
</script>

<template>
  <DropdownMenuRoot>
    <DropdownMenuTrigger as-child>
      <Button
        variant="ghost"
        :aria-label="t('app.language')"
        class="group h-10 gap-0 px-2.5 data-[state=open]:bg-muted data-[state=open]:text-foreground lg:h-9"
      >
        <Languages />
        <HoverLabel>{{ LANGUAGES[locale] }}</HoverLabel>
        <ChevronDown class="ml-1 size-3.5! text-faint" />
      </Button>
    </DropdownMenuTrigger>
    <DropdownMenuPortal>
      <DropdownMenuContent align="end" :side-offset="6" class="z-50 w-42 floating p-1">
        <DropdownMenuRadioGroup :model-value="locale" @update:model-value="choose">
          <DropdownMenuRadioItem
            v-for="(name, code) in LANGUAGES"
            :key="code"
            :value="code"
            :lang="code"
            class="flex cursor-pointer items-center justify-between rounded-md px-2 py-1.5 text-sm outline-none data-highlighted:bg-muted"
          >
            {{ name }}
            <DropdownMenuItemIndicator>
              <Check class="size-3.5 text-success" :stroke-width="2.5" />
            </DropdownMenuItemIndicator>
          </DropdownMenuRadioItem>
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenuPortal>
  </DropdownMenuRoot>
</template>
