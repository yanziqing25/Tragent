import type { components } from './schema'

type Schemas = components['schemas']

export type BrokerName = Schemas['BrokerName']
export type AccountView = Schemas['AccountView']
export type Activity = Schemas['Activity']
export type BrokerCredentials = Schemas['BrokerCredentials']
export type CriticVerdict = Schemas['CriticVerdict']
export type DataWarning = Schemas['DataWarning']
export type DeploymentList = Schemas['DeploymentList']
export type DeploymentRun = Schemas['Run']
export type DeploymentView = Schemas['DeploymentView']
export type Notice = Schemas['Notice']
export type Order = Schemas['Order']
export type OrderRequest = Schemas['OrderRequest']
export type PerformanceMetrics = Schemas['PerformanceMetrics']
export type Position = Schemas['Position']
export type ReportCandidate = Schemas['ReportCandidate']
export type ReportCandidateSegment = Schemas['ReportCandidateSegment']
export type ResearchGoalView = Schemas['ResearchGoalView']
export type ResearchReportView = Schemas['ResearchReportView']
export type ResearchTaskSummary = Schemas['ResearchTaskSummary']
export type ResearchTaskView = Schemas['ResearchTaskView']
export type ResumeResearchRequest = Schemas['ResumeResearchRequest']
export type HistoryTrade = Schemas['HistoryTrade']
export type Statement = Schemas['Statement']
export type StrategyName = Schemas['StrategyName']
export type StudyStep = Schemas['StudyStep']
export type TaskProgress = Schemas['TaskProgress']
export type TaskStatus = Schemas['TaskStatus']
export type TradeEvent = Schemas['TradeEvent']
export type USSession = Schemas['StatusView']['session']

export type SegmentName = ReportCandidateSegment['segment']

// The SSE endpoint is documented as a generic event stream, so its payloads are typed here.

export interface AgentEvent {
  source: 'goal_parser' | 'workflow' | 'research_agent' | 'critic_agent'
  tool_name: string | null
  progress: TaskProgress | null
  activity: Activity | null
}

export type TaskStreamEvent =
  | { type: 'agent'; data: AgentEvent }
  | { type: 'result'; data: ResearchTaskView }
  | { type: 'error'; data: { detail: Notice } }

// The trading WebSocket is not in the OpenAPI schema, so its messages are typed here.
export type AccountSnapshot = Pick<
  AccountView,
  'broker_account_id' | 'broker' | 'balances' | 'positions' | 'priced_at' | 'synced_at'
>

export type TradingMessage =
  { type: 'order'; data: Order } | { type: 'account'; data: AccountSnapshot }
