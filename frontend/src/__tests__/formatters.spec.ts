import { describe, expect, it } from 'vitest'

import { displayTimestamp, formatMoney, formatPercent, formatShares } from '@/lib/formatters'

describe('formatters', () => {
  it('formats money and percentages', () => {
    expect(formatMoney(1234.5, 'USD')).toBe('$1,234.50')
    expect(formatMoney(12.3, 'USD', true)).toBe('+$12.30')
    expect(formatMoney(null, 'USD')).toBe('—')
    expect(formatPercent(0.1032, { signed: true })).toBe('+10.32%')
    expect(formatPercent(-0.0269)).toBe('-2.69%')
    expect(formatPercent(null)).toBe('—')
  })

  it('preserves fractional shares without padding whole shares', () => {
    expect(formatShares(1234)).toBe('1,234')
    expect(formatShares(0.000125)).toBe('0.000125')
    expect(formatShares(-2.5)).toBe('-2.5')
    expect(formatShares(null)).toBe('—')
  })

  it('renders minute timestamps in US Eastern time', () => {
    expect(displayTimestamp('2024-01-02T15:30:45Z', '1m')).toBe('2024-01-02 10:30:45')
    expect(displayTimestamp('2024-01-02T00:00:00', '1d')).toBe('2024-01-02')
  })
})
