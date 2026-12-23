import { describe, expect, it } from 'vitest'

import type { ResearchGoalView, TaskProgress } from '@/api/types'
import { activityName, goalPending, studyPlan } from '@/lib/progress'

import { taskView } from './fixtures'

const goal: ResearchGoalView = {
  objective: 'Research ZS daily bars.',
  symbol: 'ZS',
  bar_interval: '1d',
  direction: 'long',
  start_date: '2023-11-03',
  end_date: '2026-11-03',
  training_sessions: null,
  test_sessions: null,
  allowed_strategies: null,
  max_drawdown_limit: null,
  benchmark_symbol: 'SPY',
  request_issue: null,
  request_issue_detail: null,
  transaction_cost_bps: 0,
  slippage_bps: 1,
  borrow_bps: 50,
  avoid_earnings: false,
  avoid_fed_decisions: false,
}

describe('study progress', () => {
  it('names the activity from the event source and Tool', () => {
    const event = {
      source: 'research_agent',
      tool_name: 'run_training_backtest',
      progress: null,
      activity: null,
    } as const
    expect(activityName(event)).toBe('Testing strategies')
    expect(activityName({ ...event, tool_name: null })).toBe('Planning the next step')
    expect(activityName({ ...event, source: 'critic_agent' })).toBe('Reviewing the draft')
  })

  it('says a draft is revised once the Critic has reviewed one', () => {
    const progress: TaskProgress = {
      active_agent: 'research',
      critic_round: 0,
      round: 3,
      round_returns: [0.1, 0.1, 0.1],
      completed_steps: ['market_data', 'round_1', 'round_2', 'round_3', 'context'],
      tested: 9,
      sent_back: 0,
      lock_request: null,
    }
    const draft = {
      source: 'research_agent',
      tool_name: 'submit_research_draft',
      progress,
      activity: null,
    } as const
    expect(activityName(draft)).toBe('Writing the research draft')
    // Submitting it hands the turn to the Critic, and only a review hands it back.
    expect(
      activityName({
        ...draft,
        progress: { ...progress, active_agent: 'critic', critic_round: 1 },
      }),
    ).toBe('Writing the research draft')
    expect(activityName({ ...draft, progress: { ...progress, critic_round: 1 } })).toBe(
      'Revising the research draft',
    )
  })

  it('marks completed steps done and counts the strategies tested so far', () => {
    const steps = studyPlan(goal, {
      active_agent: 'research',
      critic_round: 0,
      round: 1,
      round_returns: [],
      completed_steps: ['market_data'],
      tested: 4,
      sent_back: 0,
      lock_request: null,
    })
    expect(steps.map((step) => step.state)).toEqual([
      'done',
      'active',
      'upcoming',
      'upcoming',
      'upcoming',
      'upcoming',
    ])
    expect(steps.map((step) => step.note)).toEqual(['', '4 tested', '', '', '', ''])
  })

  it('lists every step as ahead while the goal waits on the user', () => {
    expect(new Set(studyPlan(goal, null).map((step) => step.state))).toEqual(new Set(['upcoming']))
  })

  it('shows the Critic reviewing a proposal, then the research it sent back for', () => {
    const reviewing: TaskProgress = {
      active_agent: 'critic',
      critic_round: 0,
      round: 1,
      round_returns: [],
      completed_steps: ['market_data'],
      tested: 6,
      sent_back: 0,
      lock_request: null,
    }
    expect(
      activityName({
        source: 'critic_agent',
        tool_name: null,
        progress: reviewing,
        activity: null,
      }),
    ).toBe('Reviewing the proposed strategy')
    const sentBack: TaskProgress = {
      ...reviewing,
      active_agent: 'research',
      sent_back: 1,
      lock_request: 'Train a rule whose logic differs.',
    }
    const plan = studyPlan(goal, sentBack)
    expect(plan.map((step) => step.state)).toEqual([
      'done',
      'sentBack',
      'upcoming',
      'upcoming',
      'upcoming',
      'upcoming',
    ])
    expect(plan[1].note).toBe('sent back once')
  })

  it('shows each tested round of a daily study by its return', () => {
    const plan = studyPlan(goal, {
      active_agent: 'research',
      critic_round: 0,
      round: 3,
      round_returns: [0.046, -0.2],
      completed_steps: ['market_data', 'round_1', 'round_2'],
      tested: 9,
      sent_back: 0,
      lock_request: null,
    })
    expect(plan.map((step) => step.title)).toEqual([
      'Load the market data',
      'Round 1: learn on the first 40%, test the next 20%',
      'Round 2: test the next 20%',
      'Round 3: test the last 20%',
      'Check company news and filings',
      'Write the draft for the Critic',
    ])
    expect(plan.map((step) => [step.state, step.note, step.change])).toEqual([
      ['done', '', null],
      ['done', '+4.60%', 0.046],
      ['done', '-20.00%', -0.2],
      ['active', '9 tested', null],
      ['upcoming', '', null],
      ['upcoming', '', null],
    ])
  })

  it('keeps a minute study to its training, review, and one test', () => {
    const minute = { ...goal, bar_interval: '1m' as const }
    const reviewing: TaskProgress = {
      active_agent: 'critic',
      critic_round: 0,
      round: 1,
      round_returns: [],
      completed_steps: ['market_data'],
      tested: 3,
      sent_back: 0,
      lock_request: null,
    }
    expect(studyPlan(minute, reviewing).map((step) => step.state)).toEqual([
      'done',
      'done',
      'active',
      'upcoming',
      'upcoming',
      'upcoming',
    ])
    const tested = studyPlan(minute, {
      ...reviewing,
      active_agent: 'research',
      round_returns: [0.01],
      completed_steps: ['market_data', 'round_1'],
    })
    expect(tested.map((step) => step.state)).toEqual([
      'done',
      'done',
      'done',
      'done',
      'active',
      'upcoming',
    ])
  })

  it('says what happens to a sent answer or approval until the worker applies it', () => {
    const awaiting = taskView({ status: 'awaiting_confirmation', run_state: null, progress: null })
    const answer = { answer: 'Short only.' }

    expect(goalPending(awaiting, null, false, null)).toBeNull()
    expect(goalPending(awaiting, answer, true, null)).toBe('Reading your answer')
    expect(goalPending({ ...awaiting, run_state: 'queued' }, answer, false, null)).toBe(
      'Waiting for a free worker',
    )
    expect(
      goalPending({ ...awaiting, run_state: 'running' }, { action: 'approve' }, false, null),
    ).toBe('Starting the research')
    // After a reload the page does not know what was sent, so it names the latest event.
    expect(goalPending({ ...awaiting, run_state: 'running' }, null, false, null)).toBe(
      'The agents are working…',
    )
    expect(goalPending(taskView({ status: 'running' }), answer, false, null)).toBeNull()
  })
})
