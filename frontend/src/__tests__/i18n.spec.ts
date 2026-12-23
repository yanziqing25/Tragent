import { afterEach, describe, expect, it } from 'vitest'
import { nextTick } from 'vue'

import { ApiError } from '@/api/client'
import { locale, t } from '@/i18n'
import { errorMessage } from '@/lib/errors'
import { noticeText, warningText } from '@/lib/notices'
import { taskStatus } from '@/lib/status'

afterEach(() => {
  locale.value = 'en'
})

describe('languages', () => {
  it('words warnings in the plural form their count needs', () => {
    expect(warningText({ code: 'minute_bars_missing', symbol: 'ZS', count: 1 })).toBe(
      'ZS: 1 regular-session minute bar is missing',
    )
    expect(warningText({ code: 'minute_bars_missing', symbol: 'ZS', count: 3 })).toBe(
      'ZS: 3 regular-session minute bars are missing',
    )
    expect(warningText({ code: 'same_asset_and_benchmark', symbol: 'SPY' })).toBe(
      'The asset and benchmark are both SPY, so their buy-and-hold paths are the same.',
    )
  })

  it('switches every label, notice, and error to the chosen language and remembers it', async () => {
    locale.value = 'zh-Hans'
    await nextTick()

    expect(taskStatus({ status: 'running', run_state: null, can_resume: false }).label).toBe(
      '运行中',
    )
    expect(noticeText({ code: 'run_waiting_on_orders', params: { session: '2026-10-26' } })).toBe(
      '正在等待 2026-10-26 的订单完成',
    )
    expect(errorMessage(new ApiError(409, 'task_busy'))).toBe('该研究任务已在排队或运行中。')
    expect(document.documentElement.lang).toBe('zh-Hans')
    expect(localStorage.getItem('tragent.language')).toBe('zh-Hans')

    locale.value = 'zh-Hant'
    expect(taskStatus({ status: 'running', run_state: null, can_resume: false }).label).toBe(
      '執行中',
    )
    locale.value = 'ja'
    expect(taskStatus({ status: 'running', run_state: null, can_resume: false }).label).toBe(
      '実行中',
    )
    locale.value = 'ko'
    expect(taskStatus({ status: 'running', run_state: null, can_resume: false }).label).toBe(
      '실행 중',
    )
    locale.value = 'de'
    expect(taskStatus({ status: 'running', run_state: null, can_resume: false }).label).toBe(
      'Läuft',
    )
    locale.value = 'es'
    expect(taskStatus({ status: 'running', run_state: null, can_resume: false }).label).toBe(
      'En ejecución',
    )
  })

  it('uses the singular for zero in French', () => {
    locale.value = 'fr'
    expect(t('report.strategiesShown', 0)).toBe('0 stratégie')
    expect(t('report.strategiesShown', 2)).toBe('2 stratégies')
  })
})
