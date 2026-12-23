import type {
  CriticVerdict,
  DeploymentView,
  Order,
  ResearchTaskView,
  TaskStatus,
} from '@/api/types'
import { t } from '@/i18n'

export type Tone = 'neutral' | 'success' | 'info' | 'warning' | 'danger'

export interface StatusPresentation {
  label: string
  tone: Tone
  /** A live state the worker is still changing. */
  pulse: boolean
}

const TASK_TONE: Record<TaskStatus, Tone> = {
  awaiting_clarification: 'warning',
  awaiting_confirmation: 'warning',
  running: 'info',
  selected: 'success',
  no_strategy: 'neutral',
  critic_rejected: 'danger',
  failed: 'danger',
  budget_exhausted: 'warning',
  rejected: 'neutral',
}

/** A task a worker holds is queued or live, even before its status shows the decision it carries. */
export const taskStatus = (
  task: Pick<ResearchTaskView, 'status' | 'can_resume' | 'run_state'>,
): StatusPresentation => {
  if (task.run_state === 'queued')
    return { label: t('status.task.queued'), tone: 'neutral', pulse: true }
  // A run a worker holds is live, even where a stored summary still offers to resume it.
  if (task.run_state === 'running' || (task.status === 'running' && !task.can_resume))
    return { label: t('status.task.running'), tone: 'info', pulse: true }
  if (task.status === 'running')
    return { label: t('status.task.paused'), tone: 'warning', pulse: false }
  return { label: t(`status.task.${task.status}`), tone: TASK_TONE[task.status], pulse: false }
}

const VERDICT_TONE: Record<CriticVerdict, Tone> = {
  accept: 'success',
  revise: 'warning',
  reject: 'danger',
}

export const criticVerdict = (verdict: CriticVerdict) => ({
  label: t(`status.verdict.${verdict}`),
  tone: VERDICT_TONE[verdict],
})

const ORDER_TONE: Record<Order['status'], Tone> = {
  pending_submit: 'neutral',
  submitted: 'info',
  partially_filled: 'info',
  filled: 'success',
  cancelled: 'neutral',
  rejected: 'danger',
}

export const orderStatus = (status: Order['status']) => ({
  label: t(`status.order.${status}`),
  tone: ORDER_TONE[status],
})

/** An order the broker may still fill, so it can be cancelled. */
export const isOpenOrder = (order: Pick<Order, 'status'>) =>
  !['filled', 'cancelled', 'rejected'].includes(order.status)

const DEPLOYMENT_TONE: Record<DeploymentView['status'], Tone> = {
  active: 'success',
  paused: 'warning',
  stopped: 'neutral',
}

export const deploymentStatus = (status: DeploymentView['status']) => ({
  label: t(`status.deployment.${status}`),
  tone: DEPLOYMENT_TONE[status],
})
