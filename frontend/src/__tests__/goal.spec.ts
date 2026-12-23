import { describe, expect, it } from 'vitest'

import type { ResearchGoalView } from '@/api/types'
import { goalIssue, goalRows, goalSummary } from '@/lib/goal'

const goal: ResearchGoalView = {
  objective: 'Study ZS.',
  symbol: 'ZS',
  bar_interval: '1d',
  direction: 'both',
  start_date: '2023-11-03',
  end_date: '2026-11-03',
  training_sessions: null,
  test_sessions: null,
  allowed_strategies: ['rule'],
  max_drawdown_limit: 0.2,
  benchmark_symbol: 'SPY',
  request_issue: null,
  request_issue_detail: null,
  transaction_cost_bps: 5,
  slippage_bps: 5,
  borrow_bps: 50,
  avoid_earnings: true,
  avoid_fed_decisions: false,
}

describe('goal', () => {
  it('tells what the request stated from what the system filled in', () => {
    const rows = goalRows({
      goal,
      defaulted_fields: [
        'end_date',
        'benchmark_symbol',
        'transaction_cost_bps',
        'slippage_bps',
        'borrow_bps',
        'avoid_fed_decisions',
      ],
      missing_goal_fields: [],
    })
    const states = Object.fromEntries(rows.map((row) => [row.label, [row.value, row.state]]))

    expect(states.Period).toEqual(['2023-11-03 → 2026-11-03', 'stated'])
    expect(states['Max drawdown']).toEqual(['20.0%', 'stated'])
    expect(states.Benchmark).toEqual(['SPY', 'default'])
    expect(states['Borrow fee']).toEqual(['50 bps a year', 'default'])
    expect(states['Flat before earnings']).toEqual(['Yes', 'stated'])
    expect(states['Flat on Fed decision days']).toEqual(['No', 'default'])
  })

  it('shows what to answer in place of a field the Goal Parser needs', () => {
    const minute = {
      ...goal,
      bar_interval: '1m',
      start_date: null,
      benchmark_symbol: null,
    } as const
    const rows = goalRows({
      goal: minute,
      defaulted_fields: [],
      missing_goal_fields: ['training_sessions', 'test_sessions'],
    })

    expect(rows.find((row) => row.state === 'missing')).toEqual({
      label: 'Sessions',
      value: 'Complete in-sample trading days, at most 180 with the out-of-sample ones',
      state: 'missing',
    })
  })

  it('asks for the dates a daily period still needs', () => {
    const undated = { ...goal, start_date: null, end_date: null }
    const asked = (missing_goal_fields: string[]) =>
      goalRows({ goal: undated, defaulted_fields: [], missing_goal_fields }).find(
        (row) => row.state === 'missing',
      )?.value

    expect(asked(['start_date', 'end_date'])).toBe('Enter the start and end dates')
    expect(asked(['start_date'])).toBe('Enter the start date')
  })

  it('words a request issue as the model did, or by its kind', () => {
    const blocked = { ...goal, request_issue: 'unsupported_request' } as const
    const missing_goal_fields = ['request_details']

    expect(goalIssue({ goal, missing_goal_fields: [] })).toBeNull()
    expect(goalIssue({ goal: blocked, missing_goal_fields })).toBe(
      'Research covers daily or one-minute bars of US stocks; change the request',
    )
    expect(
      goalIssue({
        goal: { ...blocked, request_issue_detail: 'Options are not covered.' },
        missing_goal_fields,
      }),
    ).toBe('Options are not covered.')
  })

  it('sums a confirmed goal up on one line', () => {
    expect(goalSummary(goal)).toBe(
      'Daily · 2023-11-03 → 2026-11-03 · Benchmark SPY · Long and short · Max drawdown 20% · Flat before earnings · 5 + 5 bps',
    )
  })
})
