import { describe, expect, it } from 'vitest'

import type { DeploymentView } from '@/api/types'
import {
  candidateLabel,
  deployedStrategyLabel,
  formatExpression,
  ruleSides,
  studyTitle,
} from '@/lib/strategy'

describe('strategy wording', () => {
  it.each([
    [{ strategy_name: 'rule', rule: { name: 'RSI dip in an uptrend' } }, 'RSI dip in an uptrend'],
    [{ strategy_name: 'rsi_vwap_exit', rule: null }, 'RSI · VWAP entry and exit'],
  ] as const)('labels %j as %s', (candidate, label) => {
    expect(candidateLabel(candidate)).toBe(label)
  })

  it('names a deployed rule by itself and a fixed policy by its strategy', () => {
    const policy = (strategy: unknown) => ({ strategy }) as DeploymentView['policy']
    expect(deployedStrategyLabel(policy({ name: 'RSI dip in an uptrend' }))).toBe(
      'RSI dip in an uptrend',
    )
    expect(deployedStrategyLabel(policy({ policy: 'rsi_vwap_exit' }))).toBe(
      'RSI · VWAP entry and exit',
    )
  })

  it('writes rule conditions as formulas with only the brackets they need', () => {
    const rsi = { op: 'rsi', args: ['close'], window: 14 }
    const stop = {
      op: 'lt',
      args: [
        'close',
        {
          op: 'sub',
          args: ['high_since_entry', { op: 'mul', args: [3, { op: 'atr', args: [], window: 14 }] }],
        },
      ],
    }
    expect(formatExpression({ op: 'or', args: [{ op: 'gt', args: [rsi, 60] }, stop] })).toBe(
      'rsi(close, 14) > 60 or close < high_since_entry − 3 × atr(14)',
    )
    expect(
      formatExpression({
        op: 'and',
        args: [
          {
            op: 'or',
            args: [
              { op: 'gt', args: ['vix', 30] },
              { op: 'not', args: [{ op: 'lt', args: ['close', 1] }] },
            ],
          },
          { op: 'gt', args: [{ op: 'sub', args: ['close', { op: 'sub', args: ['open', 1] }] }, 0] },
        ],
      }),
    ).toBe('(vix > 30 or not close < 1) and close − (open − 1) > 0')
    expect(
      ruleSides({
        name: 'Short only',
        short_entry: { op: 'gt', args: [rsi, 70] },
        short_exit: { op: 'gt', args: ['bars_held', 10] },
      }),
    ).toEqual([{ side: 'short', enter: 'rsi(close, 14) > 70', exit: 'bars_held > 10' }])
  })

  it('titles a study by its symbol, bars and strategies', () => {
    const goal = { symbol: 'AAPL', bar_interval: '1d' } as const
    expect(studyTitle({ ...goal, allowed_strategies: ['rule'] })).toBe('AAPL · daily strategy')
    expect(
      studyTitle({
        ...goal,
        symbol: 'ZS',
        bar_interval: '1m',
        allowed_strategies: ['intraday_rsi', 'rsi_vwap_exit'],
      }),
    ).toBe('ZS · 1-minute intraday RSI')
    expect(studyTitle(null)).toBe('Research task')
  })
})
