import { ApiError } from '@/api/client'
import { t } from '@/i18n'
import { noticeText } from '@/lib/notices'

export const errorMessage = (cause: unknown): string =>
  cause instanceof ApiError ? noticeText(cause) : t('notices.unknown')
