import type {
  AgentEvent,
  ResearchGoalView,
  ResearchTaskView,
  ResumeResearchRequest,
  StudyStep,
  TaskProgress,
} from '@/api/types'
import { t } from '@/i18n'
import { formatPercent } from '@/lib/formatters'

const TOOL_ACTIVITIES: Record<string, string> = {
  get_market_data: 'marketData',
  calculate_asset_statistics: 'marketData',
  study_expression: 'explore',
  run_training_backtest: 'backtest',
  propose_candidate: 'backtest',
  analyze_drawdown: 'backtest',
  search_market_context: 'context',
  submit_research_draft: 'draft',
}

/** Whether the Critic is reviewing a proposed strategy: every review before the study searches
 * company news is one. */
const reviewingProposal = (progress: TaskProgress) =>
  progress.active_agent === 'critic' && !progress.completed_steps.includes('context')

/** What the agents are doing, in words, from the latest event of the run. */
export const activityName = ({ source, tool_name, progress }: AgentEvent): string => {
  if (source === 'goal_parser') return t('study.activity.goalParser')
  if (source === 'workflow') return t('study.activity.workflow')
  if (source === 'critic_agent')
    return t(
      progress && reviewingProposal(progress)
        ? 'study.activity.lockReview'
        : 'study.activity.critic',
    )
  // Once the Critic has reviewed a draft, all that is left for Research is to revise it.
  if (progress?.critic_round && progress.active_agent === 'research')
    return t('study.activity.revision')
  return t(`study.activity.${tool_name ? TOOL_ACTIVITIES[tool_name] : 'planning'}`)
}

export interface PlanStep {
  title: string
  /** How many strategies a step has tested, how often the Critic sent it back, or what a round's
   * test returned. */
  note: string
  /** A round's return colours its note by its sign. */
  change: number | null
  state: 'done' | 'active' | 'upcoming' | 'sentBack'
}

interface Step {
  title: string
  done: (progress: TaskProgress) => boolean
  /** The round a daily step tests, or the minute step that trains or the one the Critic reviews. */
  round?: number
  training?: boolean
  review?: boolean
}

const completed = (step: StudyStep) => (progress: TaskProgress) =>
  progress.completed_steps.includes(step)

/** A daily study's three rounds, or a minute study's training, review, and test. */
const testingSteps = (minute: boolean): Step[] =>
  minute
    ? [
        {
          title: t('study.steps.minuteTraining'),
          done: (progress) => completed('round_1')(progress) || reviewingProposal(progress),
          training: true,
        },
        { title: t('study.steps.lockReview'), done: completed('round_1'), review: true },
        { title: t('study.steps.minuteFinal'), done: completed('round_1') },
      ]
    : ([1, 2, 3] as const).map((round) => ({
        title: t(
          round === 1
            ? 'study.steps.firstRound'
            : round === 3
              ? 'study.steps.lastRound'
              : 'study.steps.nextRound',
          { n: round },
        ),
        done: completed(`round_${round}`),
        round,
      }))

/** The study's steps, the first one not done yet being in progress once the goal is confirmed. */
export const studyPlan = (goal: ResearchGoalView, progress: TaskProgress | null): PlanStep[] => {
  const steps: Step[] = [
    { title: t('study.steps.marketData'), done: completed('market_data') },
    ...testingSteps(goal.bar_interval === '1m'),
    { title: t('study.steps.context'), done: completed('context') },
    { title: t('study.steps.draft'), done: completed('draft') },
  ]
  if (!progress)
    return steps.map(({ title }) => ({ title, note: '', change: null, state: 'upcoming' }))
  const active = steps.findIndex((step) => !step.done(progress))
  return steps.map((step, index) => {
    const reviewed = step.review || (step.round !== undefined && index === active)
    const state =
      reviewed && progress.lock_request
        ? 'sentBack'
        : active === -1 || index < active
          ? 'done'
          : index === active
            ? 'active'
            : 'upcoming'
    const change = step.round ? (progress.round_returns[step.round - 1] ?? null) : null
    const note =
      change !== null
        ? formatPercent(change, { signed: true })
        : state === 'sentBack' || (step.review && progress.sent_back)
          ? t('study.steps.sentBackCount', progress.sent_back)
          : (step.training || (step.round && index === active)) && progress.tested
            ? t('study.steps.tested', { n: progress.tested })
            : ''
    return { title: step.title, note, change, state }
  })
}

/** What a worker is doing with the user's decision on the goal: null when the goal waits on the
 * user. ``sent`` is the decision this page sent, unknown after a reload. */
export const goalPending = (
  task: ResearchTaskView,
  sent: ResumeResearchRequest | null,
  sending: boolean,
  event: AgentEvent | null,
): string | null => {
  const awaiting =
    task.status === 'awaiting_clarification' || task.status === 'awaiting_confirmation'
  if (!awaiting || !(sending || task.run_state)) return null
  if (task.run_state === 'queued') return t('task.pending.queued')
  if (sent?.action === 'approve') return t('task.pending.starting')
  if (sent?.answer) return t('study.activity.workflow')
  return event ? activityName(event) : t('task.working')
}
