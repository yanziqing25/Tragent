import type { DataWarning, Notice } from '@/api/types'
import { t } from '@/i18n'

/** A server notice, such as a refusal, a run note or an order rejection, in the reader's language. */
export const noticeText = ({ code, params }: Notice): string => t(`notices.${code}`, params)

/** A data or run warning; a counted one picks its plural form from the count. */
export const warningText = (warning: DataWarning): string =>
  t(`warnings.${warning.code}`, { ...warning }, warning.count ?? 1)
