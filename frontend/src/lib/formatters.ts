import type { ResearchReportView } from '@/api/types'
import { locale } from '@/i18n'

const eastern = new Intl.DateTimeFormat('en-CA', {
  timeZone: 'America/New_York',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
})

/** An amount in a currency, or a dash before it is known. Research reports are in USD. */
export const formatMoney = (
  value: number | null | undefined,
  currency: string,
  signed = false,
): string =>
  value == null
    ? '—'
    : new Intl.NumberFormat(locale.value, {
        style: 'currency',
        currency,
        signDisplay: signed ? 'exceptZero' : 'auto',
      }).format(value)

export const formatPercent = (
  value: number | null | undefined,
  { signed = false, digits = 2 } = {},
): string =>
  value == null
    ? '—'
    : new Intl.NumberFormat(locale.value, {
        style: 'percent',
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
        signDisplay: signed ? 'exceptZero' : 'auto',
      }).format(value)

export const formatNumber = (
  value: number | null | undefined,
  digits = 2,
  signed = false,
): string =>
  value == null
    ? '—'
    : new Intl.NumberFormat(locale.value, {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
        signDisplay: signed ? 'exceptZero' : 'auto',
      }).format(value)

/** IBKR positions and fills can include fractional shares. */
export const formatShares = (value: number | null): string =>
  value === null
    ? '—'
    : new Intl.NumberFormat(locale.value, { maximumFractionDigits: 8 }).format(value)

export const formatUpdated = (value: string): string =>
  new Intl.DateTimeFormat(locale.value, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  }).format(new Date(value))

export const formatClock = (value: string): string =>
  new Intl.DateTimeFormat(locale.value, {
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  }).format(new Date(value))

export const formatDay = (value: string): string =>
  new Intl.DateTimeFormat(locale.value, { month: 'short', day: 'numeric' }).format(new Date(value))

/** Items joined the way the language lists them, such as "a, b, and c". */
export const formatList = (items: string[]): string =>
  new Intl.ListFormat(locale.value, { type: 'conjunction' }).format(items)

const easternTimestamp = (value: string): string =>
  eastern.format(new Date(value)).replace(', ', ' ')

/** Daily bars show the date; minute bars show US Eastern exchange time. */
export const displayTimestamp = (
  value: string,
  barInterval: ResearchReportView['bar_interval'],
): string => (barInterval === '1d' ? value.slice(0, 10) : easternTimestamp(value))

/** A gain's or a loss's ink; nothing for zero or no number. */
export const signTone = (value: number | null | undefined) =>
  value == null || value === 0 ? '' : value > 0 ? 'text-success' : 'text-destructive'
