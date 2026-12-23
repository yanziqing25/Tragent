import { format as echartsFormat } from 'echarts/core'
import type {
  EChartsOption,
  LineSeriesOption,
  MarkAreaComponentOption,
  MarkLineComponentOption,
  MarkPointComponentOption,
  TooltipComponentFormatterCallbackParams,
} from 'echarts'

import type { ResearchReportView, SegmentName, TradeEvent } from '@/api/types'
import { t } from '@/i18n'
import { displayTimestamp, formatMoney, formatNumber, formatPercent } from '@/lib/formatters'
import { candidateSegment, orderedCandidates, tradeBuys } from '@/lib/report'
import { candidateLabel } from '@/lib/strategy'

export type ChartMetric = 'equity' | 'drawdown'

/** How far each point sits below the highest equity so far, measured from at least the start. */
export const drawdown = (equity: readonly number[]): number[] => {
  let high = 1
  return equity.map((value) => {
    high = Math.max(high, value)
    return value / high - 1
  })
}

export interface ChartState {
  visible: string[]
  showAsset: boolean
  showBenchmark: boolean
  metric: ChartMetric
}

// A canvas cannot read the theme's CSS variables, so the inks it shares with the page are repeated.
export const CHART_PALETTE = {
  light: {
    text: '#09090b',
    muted: '#52525b',
    faint: '#71717a',
    grid: '#f4f4f5',
    axis: '#e4e4e7',
    asset: '#a1a1aa',
    benchmark: '#3f3f46',
    walkForward: '#18181b',
    buy: '#16a34a',
    sell: '#dc2626',
    gainFill: 'rgba(22, 163, 74, 0.07)',
    lossFill: 'rgba(220, 38, 38, 0.07)',
  },
  dark: {
    text: '#fafafa',
    muted: '#a1a1aa',
    faint: '#8b8b93',
    grid: '#1c1c1f',
    axis: '#27272a',
    asset: '#71717a',
    benchmark: '#d4d4d8',
    walkForward: '#fafafa',
    buy: '#22c55e',
    sell: '#ef4444',
    gainFill: 'rgba(34, 197, 94, 0.1)',
    lossFill: 'rgba(239, 68, 68, 0.1)',
  },
}
export type ChartPalette = (typeof CHART_PALETTE)['light']

/** B/S tags sit on the asset line: one strategy, the asset shown, equity view. */
const tagsVisible = (state: ChartState): boolean =>
  state.visible.length === 1 && state.showAsset && state.metric === 'equity'

/** A B/S tag on the asset line. */
export interface ChartTag {
  index: number
  value: number
  text: string
  color: string
  /** Buys stand below the line; sells hang above it. */
  below: boolean
}

// A rounded tag with a stem whose tip marks the traded price. A bare point mirrors each tag
// across its tip, so the tip is the symbol's centre: ECharts scales a symbol about its centre,
// and a pinned tag then grows in place.
const TAG_ABOVE =
  'path://M3,0H17A3,3,0,0,1,20,3V17A3,3,0,0,1,17,20H11V28H9V20H3A3,3,0,0,1,0,17V3A3,3,0,0,1,3,0ZM10,56L10,56'
const TAG_BELOW =
  'path://M10,0L10,0M9,28H11V36H17A3,3,0,0,1,20,39V53A3,3,0,0,1,17,56H3A3,3,0,0,1,0,53V39A3,3,0,0,1,3,36H9Z'
const TAG_HEIGHT = 24

/** The tags as marks: a pinned one grows by a fifth and the rest fade behind it. The letter is
 * placed in proportion, so it scales with its square. */
const tagMarks = (tags: ChartTag[], pinned: number | null) =>
  tags.map((tag): NonNullable<MarkPointComponentOption['data']>[number] => {
    const opacity = pinned === null || tag.index === pinned ? 1 : 0.3
    const height = tag.index === pinned ? TAG_HEIGHT * 1.2 : TAG_HEIGHT
    return {
      name: tag.text,
      coord: [tag.index, tag.value],
      value: tag.text,
      symbol: tag.below ? TAG_BELOW : TAG_ABOVE,
      symbolSize: [(height * 17) / 24, height * 2],
      itemStyle: { color: tag.color, opacity },
      label: {
        position: ['50%', tag.below ? '82.14%' : '17.86%'],
        color: `rgba(255, 255, 255, ${opacity})`,
      },
    }
  })

// The tags ride on a series of their own, so pinning one updates nothing else in the chart.
const TAG_SERIES = 'tags'

const followTooltip = (held: boolean) => ({
  triggerOn: held ? ('none' as const) : ('mousemove|click|mousewheel' as const),
  alwaysShowContent: held,
})

/** Holds the tooltip on a trade's bar and lifts its tag, or with null lets both go. */
export const holdTrade = (tags: ChartTag[], index: number | null): EChartsOption => ({
  tooltip: followTooltip(index !== null),
  series: [{ type: 'line', id: TAG_SERIES, markPoint: { data: tagMarks(tags, index) } }],
})

export interface SegmentPlot {
  option: EChartsOption
  tags: ChartTag[]
}

interface RoundTrip {
  open: number
  close: number
  gained: boolean
}

/** Each stretch in the market, from leaving cash to returning to it; one still open ends on the
 * last bar and is judged by the strategy's equity. */
const roundTrips = (trades: TradeEvent[], timestamps: string[], equity: number[]): RoundTrip[] => {
  const trips: RoundTrip[] = []
  let open: number | null = null
  let profit = 0
  for (const trade of trades) {
    const index = timestamps.indexOf(trade.date)
    open ??= index
    profit += trade.realized_profit ?? 0
    if (trade.position_quantity_after === 0) {
      trips.push({ open, close: index, gained: profit >= 0 })
      open = null
      profit = 0
    }
  }
  const last = timestamps.length - 1
  if (open !== null) trips.push({ open, close: last, gained: equity[last] >= equity[open] })
  return trips
}

/** Day starts and the 12:00 and 14:00 bars of minute data, which label its time axis. */
const sessionMarks = (timestamps: string[]) => {
  const dayStarts = new Set<number>()
  const hours = new Set<number>()
  timestamps.forEach((value, index) => {
    const previous = timestamps[index - 1]
    if (previous?.slice(0, 10) !== value.slice(0, 10)) dayStarts.add(index)
    else if (
      previous.slice(11, 13) !== value.slice(11, 13) &&
      ['12', '14'].includes(value.slice(11, 13))
    )
      hours.add(index)
  })
  // Over a few days the hours crowd the dates out, so only the dates stay.
  if (dayStarts.size > 4) hours.clear()
  return { dayStarts, hours }
}

interface Point {
  value: number
  trade?: TradeEvent
}

/** A strategy's trades on the asset line: each round trip shaded and joined by its outcome, and a
 * B/S tag on every trade. `timestamps` are the axis labels of the bars `bars` names. */
const tradeMarks = (
  trades: TradeEvent[],
  bars: { timestamps: string[]; asset_equity: number[] },
  timestamps: string[],
  equity: number[],
  palette: ChartPalette,
) => {
  const trips = roundTrips(trades, bars.timestamps, equity)
  const tripColor = (trip: RoundTrip) => (trip.gained ? palette.buy : palette.sell)
  const markArea: MarkAreaComponentOption = {
    silent: true,
    animationDuration: 300,
    data: trips.map((trip): NonNullable<MarkAreaComponentOption['data']>[number] => [
      {
        xAxis: timestamps[trip.open],
        itemStyle: { color: trip.gained ? palette.gainFill : palette.lossFill },
      },
      { xAxis: timestamps[trip.close] },
    ]),
  }
  const markLine: MarkLineComponentOption = {
    silent: true,
    symbol: 'none',
    animationDuration: 300,
    label: { show: false },
    emphasis: { disabled: true },
    data: trips.map((trip): NonNullable<MarkLineComponentOption['data']>[number] => [
      {
        coord: [trip.open, bars.asset_equity[trip.open]],
        lineStyle: { color: tripColor(trip), width: 1.25, type: [4, 3] },
      },
      { coord: [trip.close, bars.asset_equity[trip.close]] },
    ]),
  }
  const tags = trades.map((trade): ChartTag => {
    const index = bars.timestamps.indexOf(trade.date)
    const buys = tradeBuys(trade.action)
    return {
      index,
      value: bars.asset_equity[index],
      text: t(`report.ledger.tags.${trade.action}`),
      color: buys ? palette.buy : palette.sell,
      below: buys,
    }
  })
  return { markArea, markLine, tags }
}

/** The series the B/S tags ride on. It stays in every option, empty when no tags show: ECharts keeps
 * a removed series' marks and, when the series returns, fades the old ones out while they are off
 * the chart, so they never finish leaving and linger beside the new tags. */
const tagSeries = (tags: ChartTag[]): LineSeriesOption => ({
  type: 'line',
  id: TAG_SERIES,
  data: [],
  tooltip: { show: false },
  markPoint: {
    animationDurationUpdate: 150,
    animationEasingUpdate: 'cubicOut',
    emphasis: { disabled: true },
    label: {
      show: true,
      formatter: '{c}',
      align: 'center',
      verticalAlign: 'middle',
      fontSize: 10,
      fontWeight: 700,
    },
    data: tagMarks(tags, null),
  },
})

export const assetName = (report: ResearchReportView): string =>
  t('report.assetName', { symbol: report.symbol })

/** What both report charts draw over one stretch of bars: the asset's line, which carries the marks
 * of the trades shown, the benchmark's, and `line` for any other curve. */
const plotBars = (
  report: ResearchReportView,
  reference: ResearchReportView['references'][number],
  shown: { trades: TradeEvent[]; equity: number[] } | undefined,
  equity: boolean,
  palette: ChartPalette,
) => {
  const timestamps = reference.timestamps.map((value) =>
    displayTimestamp(value, report.bar_interval),
  )
  const marks = shown && tradeMarks(shown.trades, reference, timestamps, shown.equity, palette)
  const tradeAt = new Map(
    shown?.trades.map((trade) => [reference.timestamps.indexOf(trade.date), trade]),
  )
  // A line's points carry the trade on their bar for the tooltip. Ids let a merged update keep each
  // line in place instead of drawing it in again.
  const line = (
    id: string,
    name: string,
    values: readonly number[],
    color: string,
    options?: Partial<LineSeriesOption>,
  ): LineSeriesOption => ({
    type: 'line',
    id,
    name,
    data: (equity ? values : drawdown(values)).map((value, index): Point => ({
      value,
      trade: tradeAt.get(index),
    })),
    showSymbol: false,
    symbol: 'circle',
    symbolSize: 7,
    lineStyle: { color, width: 1.5 },
    itemStyle: { color },
    emphasis: { disabled: true },
    ...options,
  })
  return {
    timestamps,
    line,
    tags: marks?.tags ?? [],
    asset: line(
      'asset',
      assetName(report),
      reference.asset_equity,
      palette.asset,
      marks && { markArea: marks.markArea, markLine: marks.markLine },
    ),
    benchmark:
      reference.benchmark_equity && report.benchmark_symbol
        ? line(
            'benchmark',
            report.benchmark_symbol,
            reference.benchmark_equity,
            palette.benchmark,
            {
              lineStyle: { color: palette.benchmark, width: 1.5, type: [5, 4] },
            },
          )
        : null,
  }
}

export const buildSegmentOption = (
  report: ResearchReportView,
  segment: SegmentName,
  state: ChartState,
  colors: Map<string, string>,
  palette: ChartPalette,
): SegmentPlot | null => {
  const reference = report.references.find((item) => item.segment === segment)
  if (!reference) return null
  const equity = state.metric === 'equity'
  const candidates = orderedCandidates(report).filter(
    (candidate) => state.visible.includes(candidate.id) && candidateSegment(candidate, segment),
  )
  // Trade tags and tooltip trade details share one rule, so a tag is never left floating.
  const single = tagsVisible(state) ? candidates[0] : undefined
  const { timestamps, line, tags, asset, benchmark } = plotBars(
    report,
    reference,
    single && candidateSegment(single, segment),
    equity,
    palette,
  )
  const series: LineSeriesOption[] = []
  if (state.showAsset) series.push(asset)
  if (state.showBenchmark && benchmark) series.push(benchmark)
  for (const candidate of candidates) {
    const color = colors.get(candidate.id) ?? palette.text
    series.push(
      line(
        `candidate:${candidate.id}`,
        candidateLabel(candidate),
        candidateSegment(candidate, segment)!.equity,
        color,
        {
          lineStyle: { color, width: candidate.id === report.selected_candidate_id ? 2.25 : 1.75 },
        },
      ),
    )
  }
  series.push(tagSeries(tags))

  const option = chartOption(
    report,
    timestamps,
    series,
    equity,
    palette,
    single ? () => candidateLabel(single) : null,
  )
  return { option, tags }
}

/** Each round's locked strategy across its window, its trades tagged on the asset line, and each
 * round ruled off and labelled with what it returned. */
export const buildWalkForwardOption = (
  report: ResearchReportView,
  metric: ChartMetric,
  palette: ChartPalette,
): SegmentPlot | null => {
  const walk = report.walk_forward
  if (!walk) return null
  const { reference, rounds } = walk
  const equity = metric === 'equity'
  // Tags, like a segment chart's, show in the equity view only.
  const { timestamps, line, tags, asset, benchmark } = plotBars(
    report,
    reference,
    equity ? walk : undefined,
    equity,
    palette,
  )
  const starts = rounds.map((round) => reference.timestamps.indexOf(round.start))
  const end = (index: number) => starts[index + 1] ?? reference.timestamps.length - 1
  const series = benchmark ? [asset, benchmark] : [asset]
  series.push(
    // Its own ink, since it is no one candidate's line.
    line('walk-forward', t('report.walkForward'), walk.equity, palette.walkForward, {
      lineStyle: { color: palette.walkForward, width: 2.25 },
      // Each round's label sits in the strip above the plot, at the start of its window.
      markArea: {
        silent: true,
        itemStyle: { color: 'transparent' },
        label: {
          // Two short lines fit a round however narrow its window.
          position: [8, -36],
          lineHeight: 16,
          formatter: '{b}',
          rich: {
            round: { color: palette.muted, fontSize: 12 },
            gain: { color: palette.buy, fontSize: 12, fontWeight: 600 },
            loss: { color: palette.sell, fontSize: 12, fontWeight: 600 },
          },
        },
        data: rounds.map((round, index): NonNullable<MarkAreaComponentOption['data']>[number] => {
          const change = round.metrics.total_return
          return [
            {
              name: `{round|${t('report.round', { n: round.round })}}\n{${change < 0 ? 'loss' : 'gain'}|${formatPercent(change, { signed: true })}}`,
              xAxis: timestamps[starts[index]],
            },
            { xAxis: timestamps[end(index)] },
          ]
        }),
      },
      markLine: {
        silent: true,
        symbol: 'none',
        label: { show: false },
        emphasis: { disabled: true },
        lineStyle: { color: palette.asset, width: 1, type: 'solid' },
        data: starts.slice(1).map((index) => ({ xAxis: timestamps[index] })),
      },
    }),
  )
  series.push(tagSeries(tags))
  // A trade's tooltip names its round and the rule that round locked.
  const rules = rounds.map((round) => {
    const candidate = report.candidates.find((item) => item.id === round.candidate_id)
    return [t('report.round', { n: round.round }), candidate && candidateLabel(candidate)]
      .filter(Boolean)
      .join(' · ')
  })
  const ruleAt = (index: number) => rules[starts.filter((start) => start <= index).length - 1] ?? ''
  const option = chartOption(report, timestamps, series, equity, palette, ruleAt)
  // Room above the plot for the rounds' two-line labels.
  option.grid = { ...(option.grid as object), top: 52 }
  return { option, tags }
}

/** The axes, tooltip, and zoom every report chart shares. */
const chartOption = (
  report: ResearchReportView,
  timestamps: string[],
  series: EChartsOption['series'],
  equity: boolean,
  palette: ChartPalette,
  strategy: ((index: number) => string) | null,
): EChartsOption => {
  const format = (value: number) => (equity ? formatNumber(value, 4) : formatPercent(value))
  return {
    animationDuration: 900,
    animationEasing: 'cubicOut',
    textStyle: { fontFamily: 'Geist Variable, ui-sans-serif, sans-serif' },
    grid: { left: 8, right: 16, top: 28, bottom: 8, outerBoundsMode: 'same' },
    xAxis: {
      type: 'category',
      data: timestamps,
      boundaryGap: false,
      axisLine: { lineStyle: { color: palette.axis } },
      axisTick: { show: false },
      axisLabel: { color: palette.faint, hideOverlap: true },
      ...(report.bar_interval === '1m' ? sessionAxis(timestamps, palette) : {}),
    },
    yAxis: {
      type: 'value',
      scale: true,
      splitLine: { lineStyle: { color: palette.grid, type: [3, 4] } },
      axisLabel: {
        color: palette.faint,
        formatter: equity
          ? (value: number) => formatNumber(value)
          : (value: number) => formatPercent(value, { digits: 0 }),
      },
    },
    tooltip: {
      trigger: 'axis',
      ...followTooltip(false),
      confine: true,
      // ECharts' own box stays bare: the content draws the app's floating surface.
      backgroundColor: 'transparent',
      borderWidth: 0,
      padding: 0,
      shadowColor: 'transparent',
      axisPointer: { lineStyle: { color: palette.faint, type: [3, 3] } },
      formatter: (raw: TooltipComponentFormatterCallbackParams) =>
        tooltip(raw, format, strategy, palette),
    },
    dataZoom: [{ type: 'inside', zoomOnMouseWheel: 'ctrl' }],
    series,
  }
}

// Minute bars label each trading day by its date, rule a line where it starts, and mark the hours.
const sessionAxis = (timestamps: string[], palette: ChartPalette) => {
  const { dayStarts, hours } = sessionMarks(timestamps)
  return {
    axisLabel: {
      color: palette.faint,
      hideOverlap: true,
      interval: (index: number) => dayStarts.has(index) || hours.has(index),
      formatter: (value: string, index: number) =>
        dayStarts.has(index) ? `{day|${value.slice(5, 10)}}` : value.slice(11, 16),
      rich: { day: { color: palette.muted, fontWeight: 500 } },
    },
    splitLine: {
      show: true,
      interval: (index: number) => index > 0 && dayStarts.has(index),
      lineStyle: { color: palette.axis },
    },
  }
}

const tooltip = (
  raw: TooltipComponentFormatterCallbackParams,
  format: (value: number) => string,
  strategy: ((index: number) => string) | null,
  palette: ChartPalette,
): string => {
  const points = (Array.isArray(raw) ? raw : [raw]).map((item) => ({
    ...item,
    point: item.data as Point,
  }))
  if (!points.length) return ''
  const rows = points.map(
    ({ color, seriesName, point }) =>
      `<div class="flex items-center gap-1.5"><span class="size-2 rounded-xs" style="background:${String(color)}"></span><span class="flex-1 text-muted-foreground">${echartsFormat.encodeHTML(seriesName ?? '')}</span><b class="font-medium tabular-nums">${format(point.value)}</b></div>`,
  )
  const traded = strategy ? points.find(({ point }) => point.trade) : undefined
  const trade = traded?.point.trade
  if (strategy && traded && trade) {
    const buy = tradeBuys(trade.action)
    const profit =
      trade.realized_profit === null
        ? ''
        : t('report.tooltipProfit', { profit: formatMoney(trade.realized_profit, 'USD', true) })
    const detail = t('report.tooltipTrade', {
      price: formatMoney(trade.price, 'USD'),
      quantity: formatNumber(trade.quantity, 3),
      cost: formatMoney(trade.trading_cost, 'USD'),
      cash: formatMoney(trade.cash_balance_after, 'USD'),
    })
    rows.push(
      `<div class="mt-1.5 border-t pt-1.5"><b style="color:${buy ? palette.buy : palette.sell}">${t(`report.ledger.actions.${trade.action}`)} · ${echartsFormat.encodeHTML(strategy(traded.dataIndex))}</b><div class="text-muted-foreground tabular-nums">${detail}${profit}</div></div>`,
    )
  }
  return `<div class="flex min-w-50 flex-col gap-1 floating px-3 py-2"><b class="tabular-nums">${points[0].name}</b>${rows.join('')}</div>`
}
