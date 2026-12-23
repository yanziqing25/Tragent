import type {
  ReportCandidate,
  ResearchReportView,
  SegmentName,
  StrategyName,
  TradeEvent,
} from '@/api/types'

// Every backtest segment starts from this much cash, as the server's ledger does.
export const INITIAL_CAPITAL = 10_000

const STRATEGY_ORDER: StrategyName[] = ['rule', 'intraday_rsi', 'rsi_price_exit', 'rsi_vwap_exit']

// Distinct hues for up to eight candidates; the selected one always takes the first.
const CANDIDATE_COLORS = {
  light: ['#2547d0', '#7c3aed', '#0d9488', '#d97706', '#db2777', '#475569', '#65a30d', '#0891b2'],
  dark: ['#7c9bff', '#a78bfa', '#2dd4bf', '#fbbf24', '#f472b6', '#94a3b8', '#a3e635', '#22d3ee'],
}

export const candidateSegment = (candidate: ReportCandidate, segment: SegmentName) =>
  candidate.segments.find((item) => item.segment === segment)

/** Whether a trade buys shares: a buy, or a cover that buys back a short. */
export const tradeBuys = (action: TradeEvent['action']): boolean =>
  action === 'buy' || action === 'cover'

/** Whether a daily study walked through several rounds, each with a lock and a test of its own. */
export const isMultiRound = (report: ResearchReportView): boolean =>
  (report.walk_forward?.rounds.length ?? 0) > 1

/** The candidate the study locked first, selected or not, then the rest by strategy family. */
export const orderedCandidates = (report: ResearchReportView): ReportCandidate[] =>
  [...report.candidates].sort((left, right) => {
    if (left.id === report.locked_candidate_id) return -1
    if (right.id === report.locked_candidate_id) return 1
    return STRATEGY_ORDER.indexOf(left.strategy_name) - STRATEGY_ORDER.indexOf(right.strategy_name)
  })

export const candidateColors = (candidates: ReportCandidate[], dark: boolean) => {
  const palette = CANDIDATE_COLORS[dark ? 'dark' : 'light']
  return new Map(
    candidates.map((candidate, index) => [candidate.id, palette[index % palette.length]]),
  )
}

/** The market-context summary cut at its citations: its text, and between it the number of the
 * source each cited ID stands for. */
export const citedText = (
  summary: string,
  sources: ResearchReportView['market_context_sources'],
): (string | number)[] =>
  summary
    .split(/\s*\[?([0-9a-f]{24})\]?/)
    .map((part, index) =>
      index % 2 ? sources.findIndex((source) => source.id === part) + 1 : part,
    )

/** How a finished study that selected nothing came out, as its verdict banner shows it. */
export interface Outcome {
  tone: 'neutral' | 'danger'
  title: string
}
