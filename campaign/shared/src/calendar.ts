/**
 * The date, from the campaign clock.
 *
 * The clock counts hours since the scenario epoch and nothing else. Supply is the first
 * rule that cares what month it is — a ravaged farm recovers in summer and not in
 * winter — so the campaign gains a start date, and the month is read off the clock
 * against it. Hour zero is midnight at the start of that date.
 *
 * No time zones and no daylight saving: a campaign day is twenty-four hours, always.
 * Dates are worked in UTC so the server's locale cannot move midnight.
 */

import type { CampaignConfig } from './config.js';

export const HOURS_PER_DAY = 24;

/** A calendar date: month and day are 1-based, as written. */
export interface CampaignDate {
  readonly year: number;
  readonly month: number;
  readonly day: number;
}

const ISO_DATE = /^(\d{4})-(\d{2})-(\d{2})$/;

/** Milliseconds at midnight UTC of an ISO `YYYY-MM-DD`, or null if it is not a real date. */
function epochMs(iso: string): number | null {
  const m = ISO_DATE.exec(iso);
  if (m === null) return null;
  const [y, mo, d] = [Number(m[1]), Number(m[2]), Number(m[3])];
  const ms = Date.UTC(y, mo - 1, d);
  const back = new Date(ms);
  // `Date.UTC` rolls 31 February into March rather than refusing it.
  if (back.getUTCFullYear() !== y || back.getUTCMonth() !== mo - 1 || back.getUTCDate() !== d) {
    return null;
  }
  return ms;
}

/** Whether a string is a start date this calendar can count from. */
export const isCampaignDate = (iso: string): boolean => epochMs(iso) !== null;

/** The date at an hour of the campaign clock. */
export function dateAt(cfg: Pick<CampaignConfig, 'startDate'>, clockHours: number): CampaignDate {
  const start = epochMs(cfg.startDate) ?? 0;
  const d = new Date(start + Math.floor(clockHours / HOURS_PER_DAY) * 86_400_000);
  return { year: d.getUTCFullYear(), month: d.getUTCMonth() + 1, day: d.getUTCDate() };
}

/**
 * What a ravaged hex gets back in a day, as a share of what it can give.
 *
 * The month's rate spread over thirty days. A judgement, not the calendar month's length:
 * nobody wants February's farms to recover faster than March's.
 */
export function recoveryPerDay(
  cfg: Pick<CampaignConfig, 'startDate' | 'recoveryPerMonth'>,
  clockHours: number,
): number {
  return (cfg.recoveryPerMonth[dateAt(cfg, clockHours).month - 1] ?? 0) / 30;
}
