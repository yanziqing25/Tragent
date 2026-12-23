import type { ResearchGoalView, ResearchTaskView } from '@/api/types'
import { t } from '@/i18n'
import { formatList, formatPercent } from '@/lib/formatters'
import { strategyName } from '@/lib/strategy'

export interface GoalRow {
  label: string
  value: string
  /** What the request stated, what the system filled in, or what the Goal Parser still needs. */
  state: 'stated' | 'default' | 'missing'
}

const bps = (value: number | null) => (value === null ? null : t('task.goal.bps', { bps: value }))

const period = (goal: ResearchGoalView) =>
  goal.start_date && goal.end_date ? `${goal.start_date} → ${goal.end_date}` : null

const sessions = (goal: ResearchGoalView) =>
  goal.training_sessions !== null && goal.test_sessions !== null
    ? t('task.goal.sessionsValue', { training: goal.training_sessions, test: goal.test_sessions })
    : null

const yesNo = (value: boolean | null) =>
  value === null ? null : t(value ? 'task.goal.yes' : 'task.goal.no')

const bars = (goal: ResearchGoalView) =>
  goal.bar_interval && t(goal.bar_interval === '1d' ? 'task.goal.daily' : 'task.goal.minute')

/** The wording for a row's missing fields; a period missing both ends asks for them together. */
const askedField = (absent: string[]) => (absent.includes('end_date') ? 'period' : absent[0])

/** A goal's fields as rows; a field the Goal Parser needs shows what to answer in its place. */
export const goalRows = (
  task: Pick<ResearchTaskView, 'goal' | 'defaulted_fields' | 'missing_goal_fields'>,
): GoalRow[] => {
  const goal = task.goal
  if (!goal) return []
  const defaulted = new Set(task.defaulted_fields)
  const missing = new Set(task.missing_goal_fields)
  const rows: GoalRow[] = []
  const add = (label: string, value: string | null, ...fields: (keyof ResearchGoalView)[]) => {
    const absent = fields.filter((field) => missing.has(field))
    if (absent.length)
      rows.push({
        label,
        value: t(`clarification.fields.${askedField(absent)}`),
        state: 'missing',
      })
    else if (value !== null)
      rows.push({
        label,
        value,
        state: fields.every((field) => defaulted.has(field)) ? 'default' : 'stated',
      })
  }
  add(t('task.goal.symbol'), goal.symbol, 'symbol')
  add(t('task.goal.bars'), bars(goal), 'bar_interval')
  add(
    t('task.goal.direction'),
    goal.direction && t(`strategy.directions.${goal.direction}`),
    'direction',
  )
  if (goal.bar_interval === '1m') {
    add(t('task.goal.sessions'), sessions(goal), 'training_sessions', 'test_sessions')
    add(t('task.goal.cutoff'), goal.end_date, 'end_date')
  } else {
    add(t('task.goal.period'), period(goal), 'start_date', 'end_date')
  }
  add(
    t('task.goal.strategies'),
    goal.allowed_strategies && formatList(goal.allowed_strategies.map(strategyName)),
    'allowed_strategies',
  )
  add(
    t('task.goal.benchmark'),
    goal.bar_interval === '1d' && !goal.benchmark_symbol
      ? t('task.goal.noBenchmark')
      : goal.benchmark_symbol,
    'benchmark_symbol',
  )
  add(
    t('task.goal.maxDrawdown'),
    goal.max_drawdown_limit === null
      ? t('task.goal.noLimit')
      : formatPercent(goal.max_drawdown_limit, { digits: 1 }),
    'max_drawdown_limit',
  )
  add(t('task.goal.transactionCost'), bps(goal.transaction_cost_bps), 'transaction_cost_bps')
  add(t('task.goal.slippage'), bps(goal.slippage_bps), 'slippage_bps')
  // A short pays to borrow, so the fee shows once the goal can go short.
  if (goal.direction && goal.direction !== 'long')
    add(
      t('task.goal.borrow'),
      goal.borrow_bps === null ? null : t('task.goal.borrowValue', { bps: goal.borrow_bps }),
      'borrow_bps',
    )
  add(t('task.goal.avoidEarnings'), yesNo(goal.avoid_earnings), 'avoid_earnings')
  add(t('task.goal.avoidFed'), yesNo(goal.avoid_fed_decisions), 'avoid_fed_decisions')
  return rows
}

/** What keeps the request from becoming a goal, in the model's words when it gave them. */
export const goalIssue = (
  task: Pick<ResearchTaskView, 'goal' | 'missing_goal_fields'>,
): string | null => {
  const issue = task.goal?.request_issue
  if (!issue || !task.missing_goal_fields.includes('request_details')) return null
  return task.goal?.request_issue_detail ?? t(`clarification.issues.${issue}`)
}

/** A confirmed goal on one line, under the task's title. */
export const goalSummary = (goal: ResearchGoalView): string => {
  const costs =
    goal.transaction_cost_bps !== null && goal.slippage_bps !== null
      ? t('task.goal.bps', { bps: `${goal.transaction_cost_bps} + ${goal.slippage_bps}` })
      : null
  const parts = [
    bars(goal),
    goal.bar_interval === '1m' ? sessions(goal) : period(goal),
    goal.benchmark_symbol && `${t('task.goal.benchmark')} ${goal.benchmark_symbol}`,
    goal.direction && t(`strategy.directions.${goal.direction}`),
    goal.max_drawdown_limit !== null &&
      `${t('task.goal.maxDrawdown')} ${formatPercent(goal.max_drawdown_limit, { digits: 0 })}`,
    goal.avoid_earnings && t('task.goal.avoidEarnings'),
    goal.avoid_fed_decisions && t('task.goal.avoidFed'),
    costs,
  ]
  return parts.filter(Boolean).join(' · ')
}
