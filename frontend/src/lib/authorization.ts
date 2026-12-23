// The reminder to authorize a broker again comes this long before the authorization ends.
const REMIND_BEFORE_MS = 2 * 24 * 60 * 60 * 1000

/** Whether an authorization ends, or has ended, within the reminder's reach. */
export const endsSoon = (until: string | null | undefined): boolean =>
  until != null && Date.parse(until) - Date.now() < REMIND_BEFORE_MS
