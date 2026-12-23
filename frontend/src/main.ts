import { createApp } from 'vue'
import { PiniaColada } from '@pinia/colada'
import '@fontsource-variable/geist'
import '@fontsource-variable/geist-mono'

import App from './App.vue'
import { installSession } from './api/session'
import { i18n } from './i18n'
import router from './router'
import { pinia } from './stores'
import './styles/main.css'

installSession()
createApp(App).use(i18n).use(pinia).use(PiniaColada).use(router).mount('#app')
