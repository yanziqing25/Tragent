import type { DeploymentView, ReportCandidate, ResearchGoalView } from '@/api/types'
import { t } from '@/i18n'

export const strategyName = (name: ReportCandidate['strategy_name']): string =>
  t(`strategy.names.${name}`)

const STRATEGY_FAMILY = {
  rule: 'rule',
  intraday_rsi: 'intraday_rsi',
  rsi_price_exit: 'intraday_rsi',
  rsi_vwap_exit: 'intraday_rsi',
} as const

type Rule = NonNullable<ReportCandidate['rule']>
type Expression = string | number | { op: string; args: Expression[]; window?: number | null }

/** A rule's own name, or a fixed policy's name. */
export const candidateLabel = (candidate: Pick<ReportCandidate, 'strategy_name' | 'rule'>) =>
  candidate.rule?.name ?? strategyName(candidate.strategy_name)

/** A deployed rule's own name, or its fixed policy's name. */
export const deployedStrategyLabel = ({ strategy }: DeploymentView['policy']) =>
  'name' in strategy ? strategy.name : strategyName(strategy.policy)

// How tightly each operator binds, so an expression takes only the brackets it needs.
const INFIX: Record<string, [symbol: string, rank: number]> = {
  or: ['or', 1],
  and: ['and', 2],
  gt: ['>', 4],
  lt: ['<', 4],
  add: ['+', 5],
  sub: ['−', 5],
  mul: ['×', 6],
  div: ['/', 6],
}

const written = (expression: Expression, outer: number): string => {
  if (typeof expression !== 'object') return String(expression)
  const { op, args, window } = expression
  const infix = INFIX[op]
  if (infix) {
    const [symbol, rank] = infix
    // The right side of − and / binds tighter, since a − (b − c) is not a − b − c.
    const text = args
      .map((arg, index) => written(arg, index && rank >= 5 ? rank + 1 : rank))
      .join(` ${symbol} `)
    return rank < outer ? `(${text})` : text
  }
  if (op === 'not') return `not ${written(args[0], 3)}`
  if (op === 'neg') return `−${written(args[0], 7)}`
  const inner = [...args.map((arg) => written(arg, 0)), ...(window ? [String(window)] : [])]
  return `${op}(${inner.join(', ')})`
}

/** A rule condition as a formula, such as "ts_mean(close, 20) > ts_mean(close, 50)". */
export const formatExpression = (expression: Rule['long_entry'] | string | number): string =>
  expression == null ? '' : written(expression as Expression, 0)

/** The entry and exit formulas of each side a rule trades. */
export const ruleSides = (rule: Rule) =>
  (
    [
      ['long', rule.long_entry, rule.long_exit],
      ['short', rule.short_entry, rule.short_exit],
    ] as const
  )
    .filter(([, entry]) => entry)
    .map(([side, entry, exit]) => ({
      side,
      enter: formatExpression(entry),
      exit: formatExpression(exit),
    }))

/** "AAPL · daily strategy" from a goal's symbol, interval and strategies. */
export const studyTitle = (
  goal: Pick<ResearchGoalView, 'symbol' | 'bar_interval' | 'allowed_strategies'> | null,
): string => {
  if (!goal?.symbol) return t('strategy.researchTask')
  const interval = goal.bar_interval
  const bars =
    interval === '1m' ? t('strategy.minute') : interval === '1d' ? t('strategy.daily') : ''
  const families = [
    ...new Set((goal.allowed_strategies ?? []).map((name) => STRATEGY_FAMILY[name])),
  ]
  const scope =
    families.length === 1
      ? t(`strategy.families.${families[0]}`)
      : families.length
        ? t('strategy.strategies')
        : ''
  const detail = bars && scope ? t('strategy.studyTitle', { bars, scope }) : bars || scope
  return [goal.symbol, detail].filter(Boolean).join(' · ')
}

/** How far the deployment's ledger is from its backtest, or null before both are known. */
export const backtestGap = (equity: number | null, replay: number | null): number | null =>
  equity === null || !replay ? null : equity / replay - 1
