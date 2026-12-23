<template>
  <!-- An icon button's words, slid out while the button (its `group`) is hovered or focused. -->
  <span
    class="max-w-0 overflow-hidden text-small font-medium whitespace-nowrap opacity-0 transition-[max-width,margin,opacity] duration-250 ease-[cubic-bezier(0.2,0.7,0.2,1)] group-hover:ml-1.5 group-hover:max-w-32 group-hover:opacity-100 group-focus-visible:ml-1.5 group-focus-visible:max-w-32 group-focus-visible:opacity-100"
  >
    <slot />
  </span>
</template>
