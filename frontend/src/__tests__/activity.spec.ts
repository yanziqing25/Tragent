import { describe, expect, it } from 'vitest'

import type { Activity } from '@/api/types'
import { feedItem } from '@/lib/activity'

const call = (tool_name: string, fields: Partial<Activity> = {}): Activity => ({
  at: '2026-01-02T19:04:00Z',
  agent: 'research',
  tool_name,
  strategy_name: null,
  rule_name: null,
  expression: null,
  text: null,
  identifiers: {},
  metrics: {},
  ...fields,
})

describe('activity', () => {
  it('words each call from its Tool and fields', () => {
    expect(
      feedItem(call('get_market_data', { identifiers: { asset: 'MSFT', benchmark: 'SPY' } }), true)
        .title,
    ).toBe('Loaded MSFT and SPY daily bars')

    const explored = feedItem(
      call('study_expression', {
        identifiers: { kind: 'condition' },
        expression: { op: 'gt', args: ['close', { op: 'ts_mean', args: ['close'], window: 60 }] },
        metrics: { share_held: 0.58 },
      }),
      true,
    )
    expect(explored.formula).toBe('close > ts_mean(close, 60)')
    expect(explored.stats).toEqual([{ label: 'Holds on', value: '58.0%' }])

    const tested = feedItem(
      call('run_training_backtest', {
        rule_name: 'MA 20/60',
        text: 'Trends persist.',
        metrics: { total_return: 0.062, sharpe_ratio: 0.84, max_drawdown: -0.079, trade_count: 6 },
      }),
      true,
    )
    expect([tested.title, tested.text]).toEqual(['Tested MA 20/60', 'Trends persist.'])
    expect(tested.stats.map((stat) => stat.value)).toEqual(['+6.2%', '0.84', '-7.9%', '6'])
    expect([tested.headline, tested.change]).toEqual(['+6.2%', 0.062])
    expect([explored.headline, explored.change]).toEqual(['58.0%', null])
  })

  it('marks what the Critic sent back', () => {
    const revised = feedItem(
      call('submit_lock_review', {
        agent: 'critic',
        identifiers: { verdict: 'revise' },
        text: 'Test a slower cross.',
      }),
      true,
    )
    expect([revised.title, revised.sentBack]).toEqual(['Sent the proposal back', true])
    const accepted = feedItem(
      call('submit_critic_review', { agent: 'critic', identifiers: { verdict: 'accept' } }),
      true,
    )
    expect([accepted.title, accepted.sentBack]).toEqual(['Accepted the draft', false])
  })

  it('names the round of a daily study, and not of a minute one', () => {
    const proposal = call('propose_candidate', {
      rule_name: 'MA 20/60',
      identifiers: { round: '2' },
    })
    expect(feedItem(proposal, true).title).toBe('Proposed MA 20/60 for round 2')
    expect(feedItem(proposal, false).title).toBe('Proposed MA 20/60 for the final test')
    const tested = feedItem(
      call('test_locked_candidate', {
        rule_name: 'MA 20/60',
        identifiers: { round: '1' },
        metrics: { total_return: -0.05 },
      }),
      true,
    )
    expect([tested.title, tested.change]).toEqual(['Round 1: locked MA 20/60 and tested it', -0.05])
  })
})
