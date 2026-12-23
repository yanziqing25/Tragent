import { extendTailwindMerge } from 'tailwind-merge'
import { type HTMLAttributes, normalizeClass } from 'vue'

// The app's own font sizes, so a size and a text colour in one class list both stay.
const twMerge = extendTailwindMerge({
  extend: { theme: { text: ['2xs', 'code', 'small', 'md', 'title', 'hero', 'hero-lg'] } },
})

export const cn = (...inputs: HTMLAttributes['class'][]) => {
  return twMerge(normalizeClass(inputs))
}
