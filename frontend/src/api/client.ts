import createClient from 'openapi-fetch'
import { EventSourceParserStream } from 'eventsource-parser/stream'

import type { paths } from './schema'
import type { Notice, TaskStreamEvent } from './types'

/** A failed call, as the notice the server sent or one the client words itself. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    readonly params: Notice['params'] = {},
  ) {
    super(code)
    this.name = 'ApiError'
  }
}

/** The API's origin: its own domain when deployed apart from the app, else the app's. */
export const API_ORIGIN = import.meta.env.VITE_API_BASE_URL || location.origin

// Credentials let the refresh cookie travel to an API on another subdomain of the same site;
// fetch is looked up per call so tests can stub it.
export const api = createClient<paths>({
  baseUrl: API_ORIGIN,
  credentials: 'include',
  fetch: (request) => fetch(request),
})

/** Return a call's data, or throw the server's notice as an ApiError. */
export const unwrap = async <T>(
  call: Promise<{ data?: T; error?: unknown; response: Response }>,
): Promise<T> => {
  const { data, error, response } = await call
  if (response.ok) return data as T
  // Request validation failures carry FastAPI's own detail list instead of a notice.
  const notice = (error as { detail?: Partial<Notice> } | undefined)?.detail
  if (notice?.code) throw new ApiError(response.status, notice.code, notice.params)
  throw new ApiError(response.status, 'request_failed', { status: response.status })
}

/** Follow one task's live events until the server closes the stream. */
export const watchTaskEvents = async (
  threadId: string,
  signal: AbortSignal,
  onEvent: (event: TaskStreamEvent) => void,
): Promise<void> => {
  const body = await unwrap(
    api.GET('/api/research/{thread_id}/events', {
      params: { path: { thread_id: threadId } },
      headers: { Accept: 'text/event-stream' },
      parseAs: 'stream',
      signal,
    }),
  )
  const messages = body!
    .pipeThrough(new TextDecoderStream())
    .pipeThrough(new EventSourceParserStream())
  for await (const { event, data } of messages)
    onEvent({ type: event, data: JSON.parse(data) } as TaskStreamEvent)
}
