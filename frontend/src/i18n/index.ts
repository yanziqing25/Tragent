import { watchEffect } from 'vue'
import { useStorage } from '@vueuse/core'
import { createI18n } from 'vue-i18n'

import de from './de'
import en from './en'
import es from './es'
import fr from './fr'
import ja from './ja'
import ko from './ko'
import zhHans from './zh-Hans'
import zhHant from './zh-Hant'

/** Each language by its own name, sorted by that name as the language menu lists it. */
export const LANGUAGES = {
  de: 'Deutsch',
  en: 'English',
  es: 'Español',
  fr: 'Français',
  ko: '한국어',
  ja: '日本語',
  'zh-Hans': '简体中文',
  'zh-Hant': '繁體中文',
} as const
export type Language = keyof typeof LANGUAGES

const saved = useStorage<Language>('tragent.language', 'en')

export const i18n = createI18n<[typeof en], Language, false>({
  locale: saved.value,
  messages: { en, 'zh-Hans': zhHans, 'zh-Hant': zhHant, ja, ko, de, es, fr },
  // French uses the singular for 0 and 1.
  pluralRules: { fr: (choice) => (choice < 2 ? 0 : 1) },
})

export const { t, locale } = i18n.global

watchEffect(() => {
  saved.value = locale.value
  document.documentElement.lang = locale.value
})
