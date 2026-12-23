import { describe, expect, it } from 'vitest'

import type { ResearchReportView } from '@/api/types'
import { citedText } from '@/lib/report'

const [FILING, NEWS] = ['a'.repeat(24), 'b'.repeat(24)]
const sources = [{ id: FILING }, { id: NEWS }] as ResearchReportView['market_context_sources']

describe('market-context citations', () => {
  it('puts the number of its source in place of each cited ID', () => {
    const summary = `Revenue rose [${FILING}]. Risks remain [${NEWS}][${FILING}].`

    expect(citedText(summary, sources)).toEqual([
      'Revenue rose',
      1,
      '. Risks remain',
      2,
      '',
      1,
      '.',
    ])
  })

  it('leaves a summary that cites nothing as it is', () => {
    expect(citedText('No source had relevant evidence.', [])).toEqual([
      'No source had relevant evidence.',
    ])
  })
})
