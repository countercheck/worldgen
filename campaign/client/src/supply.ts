/**
 * Supply as a reader sees it: days of food and hours of fighting, never a pool.
 *
 * The engine keeps soldier-days and soldier-hours, which nobody wants to divide by the
 * strength of a division in their head. Everything shown goes through here, so the panel,
 * the roster and a report agree on what "5.2 days" means.
 */

import {
  disciplineOf,
  measureOf,
  supplyDice,
  supplyStatuses,
  type Supplied,
  type SupplyKinds,
  type SupplyStatus,
} from '@campaign/shared';

import { copy, prettify } from './copy.js';

export const supplyName = (id: string): string => copy.supply.names[id] ?? prettify(id);

export const levelName = (level: string): string => copy.supply.levels[level] ?? prettify(level);

export const measureName = (s: SupplyStatus): string => {
  const m = measureOf(s.kind);
  return m === null ? '' : (copy.supply.measures[m] ?? m);
};

/** A count of days or hours: a decimal while it is short enough for one to matter. */
export function amount(n: number): string {
  if (!Number.isFinite(n)) return copy.supply.unending;
  return n < 10 ? (Math.round(n * 10) / 10).toFixed(1) : String(Math.round(n));
}

/** `5.2 days`, and the level beside it when it is not the kind's usual one. */
export function supplyText(s: SupplyStatus): string {
  const counted = Number.isFinite(s.remaining)
    ? `${amount(s.remaining)} ${measureName(s)}`.trim()
    : copy.supply.unending;
  return s.level === s.kind.defaultDiscipline ? counted : `${counted} · ${levelName(s.level)}`;
}

/**
 * What a formation's supply is worth at the start of a battle: each kind's fullness, scored
 * and rounded as the rules do, plus what each kind's level adds — half rations, free fire.
 */
export function battleDice(kinds: SupplyKinds, s: Supplied): number {
  const statuses = supplyStatuses(kinds, s);
  const fills = Object.fromEntries(statuses.map((x) => [x.kind.id, x.fill]));
  const levels = statuses.reduce(
    (sum, x) => sum + disciplineOf(x.kind, x.level).combatDice,
    0,
  );
  return supplyDice(kinds, fills) + levels;
}
