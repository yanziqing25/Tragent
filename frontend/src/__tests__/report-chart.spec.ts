import { describe, expect, it } from 'vitest'
import type { EChartsOption, LineSeriesOption } from 'echarts'

import type { ResearchReportView, TradeEvent } from '@/api/types'
import {
  buildSegmentOption,
  buildWalkForwardOption,
  CHART_PALETTE,
  drawdown,
  type ChartState,
} from '@/lib/reportChart'
import { candidateColors, orderedCandidates } from '@/lib/report'
import { report } from './fixtures'

const state = (overrides: Partial<ChartState> = {}): ChartState => ({
  visible: ['selected'],
  showAsset: true,
  showBenchmark: true,
  metric: 'equity',
  ...overrides,
})

// The tag series stays out of the tooltip, as ECharts leaves it out.
const lines = (option: EChartsOption) =>
  (option.series as LineSeriesOption[]).filter((item) => item.id !== 'tags')

const build = (overrides: Partial<ChartState> = {}) => {
  const value = report()
  const { option, tags } = buildSegmentOption(
    value,
    'test',
    state(overrides),
    candidateColors(orderedCandidates(value), false),
    CHART_PALETTE.light,
  )!
  return { option, tags, series: lines(option), names: lines(option).map((item) => item.name) }
}

const hover = (overrides: Partial<ChartState> = {}) => {
  const { option, series } = build(overrides)
  const params = series.map((item, index) => ({
    seriesName: item.name,
    name: '2024-01-08',
    color: '#000',
    data: (item.data as unknown[])[1],
    seriesIndex: index,
  }))
  const formatter = (option.tooltip as { formatter: (raw: unknown) => string }).formatter
  return formatter(params)
}

describe('report segment chart', () => {
  it('shows a strategy name as text in the tooltip', () => {
    const value = report()
    const name = '<img src=x onerror=alert(1)>'
    value.candidates.find((item) => item.id === 'selected')!.rule!.name = name
    const { option } = buildSegmentOption(
      value,
      'test',
      state(),
      candidateColors(orderedCandidates(value), false),
      CHART_PALETTE.light,
    )!
    const series = lines(option)
    const formatter = (option.tooltip as { formatter: (raw: unknown) => string }).formatter
    const html = formatter(
      series.map((item) => ({
        seriesName: item.name,
        name: '2024-01-08',
        color: '#000',
        data: (item.data as unknown[])[1],
      })),
    )

    expect(html).not.toContain('<img')
    expect(html).toContain('&lt;img')
  })

  it('draws only the visible strategies and references', () => {
    expect(build().names).toEqual(['AAPL buy and hold', 'SPY', 'RSI 14 dip'])
    expect(build({ visible: ['selected', 'alternative'], showBenchmark: false }).names).toEqual([
      'AAPL buy and hold',
      'RSI 14 dip',
      'RSI 7 dip',
    ])
  })

  it.each([
    [{}, true],
    [{ showBenchmark: false }, true],
    [{ visible: ['selected', 'alternative'] }, false],
    [{ showAsset: false }, false],
    [{ metric: 'drawdown' as const }, false],
  ])(
    'tags trades on the asset line only for one strategy with the asset shown: %j',
    (overrides, tagged) => {
      const { option, tags } = build(overrides)
      expect(tags.length > 0).toBe(tagged)
      // The tag series stays even when empty, so ECharts never re-adds it with old marks in it.
      const tagSeries = (option.series as LineSeriesOption[]).find((item) => item.id === 'tags')!
      expect(tagSeries.markPoint!.data).toHaveLength(tags.length)
      if (tagged) {
        expect(tags[0]).toMatchObject({ text: 'B', index: 1, value: 1.02, below: true })
        expect(hover(overrides)).toContain('Buy · RSI 14 dip')
      } else {
        expect(hover(overrides)).not.toContain('Buy ·')
      }
    },
  )

  it('switches every line to drawdown values and formats them as percentages', () => {
    const { series } = build({ metric: 'drawdown' })
    const strategy = series.find((item) => item.name === 'RSI 14 dip')!
    const values = (strategy.data as { value: number }[]).map((point) => point.value)
    expect(values.map((value) => Number(value.toFixed(4)))).toEqual([0, -0.01, 0])
    expect(hover({ metric: 'drawdown' })).toContain('-1.00%')
  })

  it('measures drawdown from the highest equity, starting at the initial capital', () => {
    const points = drawdown([0.9, 1.2, 0.9, 1.3])
    expect(points.map((value) => Number(value.toFixed(4)))).toEqual([-0.1, 0, -0.25, 0])
  })

  it('leads a study that selected nothing with the candidate it locked', () => {
    const unselected = {
      ...report(),
      selected_candidate_id: null,
      locked_candidate_id: 'alternative',
    }
    expect(orderedCandidates(unselected)[0]?.id).toBe('alternative')
  })
})

const WALK_DATES = [
  '2024-01-05T00:00:00',
  '2024-01-08T00:00:00',
  '2024-01-09T00:00:00',
  '2024-01-10T00:00:00',
]

const trade = (date: string, action: 'buy' | 'sell', after: number): TradeEvent => ({
  date,
  symbol: 'AAPL',
  action,
  price: 100,
  quantity: 1,
  trading_cost: 0.1,
  net_cash: action === 'buy' ? -100.1 : 99.9,
  cash_balance_after: action === 'buy' ? 9899.9 : 9999.8,
  position_quantity_after: after,
  average_cost_after: action === 'buy' ? 100.1 : null,
  realized_profit: action === 'buy' ? null : -0.2,
})

// Two rounds of two bars: the first locked 'alternative' and traded once in and out, the second
// locked 'selected'.
const walkReport = (): ResearchReportView => {
  const value = report()
  const round = (n: number, id: string, start: number, total: number) => ({
    round: n,
    candidate_id: id,
    start: WALK_DATES[start],
    end: WALK_DATES[start + 1],
    metrics: { ...value.candidates[0].segments[1].metrics, total_return: total },
  })
  value.walk_forward = {
    rounds: [round(1, 'alternative', 0, -0.05), round(2, 'selected', 2, 0.08)],
    reference: {
      segment: 'walk_forward',
      timestamps: WALK_DATES,
      asset_equity: [1, 1.01, 1.02, 1.03],
      benchmark_equity: [1, 1.002, 1.004, 1.006],
    },
    equity: [1, 0.98, 0.99, 1.02],
    metrics: value.candidates[0].segments[1].metrics,
    trades: [trade(WALK_DATES[0], 'buy', 1), trade(WALK_DATES[1], 'sell', 0)],
    mean_exposure: 0.5,
  }
  return value
}

describe('walk-forward chart', () => {
  const build = (metric: 'equity' | 'drawdown' = 'equity') =>
    buildWalkForwardOption(walkReport(), metric, CHART_PALETTE.light)!

  it('tags every trade on the asset line and shades its round trip', () => {
    const { option, tags } = build()
    expect(tags.map((tag) => [tag.index, tag.text])).toEqual([
      [0, 'B'],
      [1, 'S'],
    ])
    const asset = (option.series as LineSeriesOption[]).find((item) => item.id === 'asset')!
    expect(asset.markArea?.data).toHaveLength(1)
  })

  it('rules off and labels each round with its return', () => {
    const { option } = build()
    const walk = (option.series as LineSeriesOption[]).find((item) => item.id === 'walk-forward')!
    expect(walk.markLine?.data).toEqual([{ xAxis: '2024-01-09' }])
    const names = (walk.markArea?.data as [{ name: string }, unknown][]).map(([from]) => from.name)
    expect(names[0]).toContain('{loss|-5.00%}')
    expect(names[1]).toContain('{gain|+8.00%}')
  })

  it("names the round and its rule in a trade's tooltip", () => {
    const { option } = build()
    const series = lines(option)
    const formatter = (option.tooltip as { formatter: (raw: unknown) => string }).formatter
    const html = formatter(
      series.map((item) => ({
        seriesName: item.name,
        name: '2024-01-08',
        color: '#000',
        data: (item.data as unknown[])[1],
        dataIndex: 1,
      })),
    )
    expect(html).toContain('RSI 7 dip')
  })

  it('leaves the tags out of the drawdown view', () => {
    expect(build('drawdown').tags).toEqual([])
  })
})
