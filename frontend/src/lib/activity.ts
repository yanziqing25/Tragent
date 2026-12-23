import type { Activity } from '@/api/types'
import { t } from '@/i18n'
import { formatClock, formatNumber, formatPercent } from '@/lib/formatters'
import { formatExpression, strategyName } from '@/lib/strategy'

export interface FeedItem {
  agent: Activity['agent']
  title: string
  /** An expression the Agent studied, as a formula. */
  formula: string
  /** The model's own words: a hypothesis, a rationale, or the Critic's request. */
  text: string | null
  /** The Critic sent something back, which the page marks. */
  sentBack: boolean
  stats: { label: string; value: string }[]
  /** The one figure a collapsed row shows. */
  headline: string
  /** A return the headline shows, whose sign colours it. */
  change: number | null
  time: string
}

const percent = (value: number | null | undefined, signed = false) =>
  formatPercent(value, { signed, digits: 1 })

// The training or test metrics a backtest or the final evaluation reports.
const performance = (metrics: Activity['metrics']) => [
  { label: t('study.feed.return'), value: percent(metrics.total_return, true) },
  { label: t('report.stats.sharpe'), value: formatNumber(metrics.sharpe_ratio) },
  { label: t('report.stats.maxDrawdown'), value: percent(metrics.max_drawdown) },
  { label: t('report.stats.trades'), value: formatNumber(metrics.trade_count, 0) },
]

/** One Agent action as the activity list words it; a daily study names each round. */
export const feedItem = (item: Activity, daily: boolean): FeedItem => {
  const { identifiers: ids, metrics } = item
  const strategy = item.rule_name ?? (item.strategy_name ? strategyName(item.strategy_name) : '')
  const verdict = ids.verdict
  let title: string
  let stats: FeedItem['stats'] = []
  let change: number | null = null
  switch (item.tool_name) {
    case 'get_market_data':
      title = t(
        ids.interval === '1m'
          ? 'study.feed.minuteBars'
          : ids.benchmark
            ? 'study.feed.dailyBarsWith'
            : 'study.feed.dailyBars',
        { symbol: ids.asset, benchmark: ids.benchmark },
      )
      break
    case 'calculate_asset_statistics':
      title = t('study.feed.statistics', { symbol: ids.asset })
      stats = [{ label: t('study.feed.return'), value: percent(metrics.total_return, true) }]
      change = metrics.total_return ?? null
      break
    case 'study_expression':
      title = t('study.feed.explore')
      stats =
        ids.kind === 'condition'
          ? [{ label: t('study.feed.held'), value: percent(metrics.share_held) }]
          : [{ label: t('study.feed.median'), value: formatNumber(metrics.p50) }]
      break
    case 'run_training_backtest':
      title = t('study.feed.backtest', { strategy })
      stats = performance(metrics)
      change = metrics.total_return ?? null
      break
    case 'analyze_drawdown':
      title = t('study.feed.drawdown', { strategy })
      break
    case 'propose_candidate':
      title = daily
        ? t('study.feed.proposeRound', { strategy, n: ids.round })
        : t('study.feed.propose', { strategy })
      break
    case 'submit_lock_review':
      title = t(verdict === 'accept' ? 'study.feed.lockAccepted' : 'study.feed.lockSentBack')
      break
    case 'test_locked_candidate':
      title = daily
        ? t('study.feed.roundTest', { strategy, n: ids.round })
        : t('study.feed.final', { strategy })
      stats = performance(metrics)
      change = metrics.total_return ?? null
      break
    case 'search_market_context':
      title = t('study.feed.context')
      break
    case 'submit_research_draft':
      title = t('study.feed.draft')
      break
    // The Critic's review of a draft.
    default:
      title = t(`study.feed.review.${verdict}`)
  }
  return {
    agent: item.agent,
    title,
    formula: formatExpression(item.expression),
    text: item.text,
    sentBack: verdict === 'revise' || verdict === 'reject',
    stats,
    headline: stats[0]?.value ?? '',
    change,
    time: formatClock(item.at),
  }
}
