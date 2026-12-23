import type {
  PerformanceMetrics,
  ReportCandidate,
  ReportCandidateSegment,
  ResearchReportView,
  ResearchTaskView,
} from '@/api/types'

const DATES = {
  training: ['2024-01-02T00:00:00', '2024-01-03T00:00:00', '2024-01-04T00:00:00'],
  test: ['2024-01-05T00:00:00', '2024-01-08T00:00:00', '2024-01-09T00:00:00'],
}

const metrics = (total_return: number): PerformanceMetrics => ({
  total_return,
  annualized_return: null,
  annualized_volatility: null,
  sharpe_ratio: 1.5,
  max_drawdown: -0.02,
  trade_count: 1,
  turnover: 0.2,
  asset_buy_and_hold_return: 0.04,
  benchmark_return: 0.01,
})

const segment = (
  name: keyof typeof DATES,
  total: number,
  trade: boolean,
): ReportCandidateSegment => ({
  segment: name,
  metrics: metrics(total),
  equity: [1, 0.99, 1 + total],
  mean_exposure: 0.5,
  trades: trade
    ? [
        {
          date: DATES[name][1],
          symbol: 'AAPL',
          action: 'buy',
          price: 100,
          quantity: 1,
          trading_cost: 0.1,
          net_cash: -100.1,
          cash_balance_after: 9899.9,
          position_quantity_after: 1,
          average_cost_after: 100.1,
          realized_profit: null,
        },
      ]
    : [],
})

const candidate = (id: string, window: number): ReportCandidate => ({
  id,
  strategy_name: 'rule',
  rule: {
    name: `RSI ${window} dip`,
    long_entry: { op: 'lt', args: [{ op: 'rsi', args: ['close'], window }, 30] },
    long_exit: { op: 'gt', args: [{ op: 'rsi', args: ['close'], window }, 70] },
  },
  hypothesis: 'Oversold dips revert.',
  segments: [segment('training', 0.02, true), segment('test', 0.03, true)],
})

export const report = (): ResearchReportView => ({
  symbol: 'AAPL',
  benchmark_symbol: 'SPY',
  bar_interval: '1d',
  direction: 'long',
  costs: { transaction_cost_bps: 5, slippage_bps: 5, borrow_bps: 50 },
  selected_candidate_id: 'selected',
  locked_candidate_id: 'selected',
  walk_forward: null,
  references: (['training', 'test'] as const).map((name) => ({
    segment: name,
    timestamps: DATES[name],
    asset_equity: [1, 1.02, 1.04],
    benchmark_equity: [1, 1.005, 1.01],
  })),
  candidates: [candidate('alternative', 7), candidate('selected', 14)],
  warnings: [],
  limitations: [],
  lock_reviews: [],
  critic_reviews: [],
  market_context_summary: null,
  market_context_sources: [],
  avoid_earnings: false,
  avoid_fed_decisions: false,
})

export const taskView = (overrides: Partial<ResearchTaskView> = {}): ResearchTaskView => ({
  thread_id: '11111111-1111-4111-8111-111111111111',
  status: 'running',
  run_state: 'running',
  can_resume: false,
  goal: null,
  missing_goal_fields: [],
  defaulted_fields: [],
  progress: {
    active_agent: 'research',
    critic_round: 0,
    round: 1,
    round_returns: [],
    completed_steps: [],
    tested: 0,
    sent_back: 0,
    lock_request: null,
  },
  activity: [],
  stop_reason: null,
  report_exists: false,
  safe_error: null,
  ...overrides,
})
