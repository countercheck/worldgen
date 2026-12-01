/**
 * Ration and ammunition orders, and what the levels do to marching, resting and fighting.
 *
 * A level is unit state (`Unit.disciplines`). This is where it reaches the rest of the
 * rules: who an order reaches, what it adds to the fatigue table, how much of a rest it
 * spoils, and what an hour of fighting uses up.
 */

import { directSubordinates, ridersOf } from './commander.js';
import type { CampaignConfig } from './config.js';
import { formationsTouch } from './despatch.js';
import type { CampaignState } from './state.js';
import { disciplineOf, type ContactRule, type SupplyKinds } from './supply.js';
import { isBroken, isPatrol, type Unit } from './unit.js';

/**
 * The formations an order to `rootId` reaches: it, and every subordinate formation
 * physically attached to it, and theirs in turn.
 *
 * Subordinate is the chain of command: the formations ridden by commanders who answer to
 * someone riding with this one. Attached means columns touching — the same test that hands
 * a despatch over without a rider. A division detached down the road is not reached, nor
 * anything under it: it gets the order by despatch like any other. Peers are never reached,
 * touching or not, because only subordinates are looked at. Patrols are left out; they
 * carry nothing. In breadth-first order from the root, so the event reads as the order
 * spread.
 */
export function cascadeOf(
  s: CampaignState,
  cfg: Pick<CampaignConfig, 'footprint'>,
  rootId: string,
): string[] {
  const root = s.units.get(rootId);
  if (root === undefined) return [];
  const out = [root.id];
  const seen = new Set(out);
  const queue: Unit[] = [root];
  while (queue.length > 0) {
    const at = queue.shift()!;
    const below = ridersOf(s, at.id)
      .flatMap((c) => directSubordinates(s, c.id))
      .map((c) => s.units.get(c.unitId))
      .filter((u): u is Unit => u !== undefined && !seen.has(u.id) && !isPatrol(u))
      .sort((a, b) => (a.id < b.id ? -1 : 1));
    for (const child of below) {
      if (seen.has(child.id) || !formationsTouch(at, child, cfg.footprint)) continue;
      seen.add(child.id);
      out.push(child.id);
      queue.push(child);
    }
  }
  return out;
}

/** Fatigue the unit's levels add to `hours` on the road: hungry men fall out sooner. */
export function rationMarchFatigue(kinds: SupplyKinds, unit: Unit, hours: number): number {
  if (isPatrol(unit) || hours <= 0) return 0;
  let perHour = 0;
  for (const k of Object.values(kinds)) {
    perHour += disciplineOf(k, unit.disciplines[k.id]).fatiguePerMarchHour;
  }
  return perHour * hours;
}

/**
 * How much of a day's rest the unit's levels let it have, as a multiplier on what a camp
 * sheds. The product across kinds, so any one level at zero — anything below full rations —
 * means no recovery however long the men sit.
 */
export function restRecovery(kinds: SupplyKinds, unit: Unit): number {
  let m = 1;
  for (const k of Object.values(kinds)) {
    m *= disciplineOf(k, unit.disciplines[k.id]).fatigueRecovery;
  }
  return Math.max(0, m);
}

/**
 * What `hours` of fighting use up, by kind, at the unit's levels: never more than it has.
 *
 * Every kind the rules spend by the combat hour. Mouths are paper strength, as for food.
 */
export function combatUse(kinds: SupplyKinds, unit: Unit, hours: number): Record<string, number> {
  const out: Record<string, number> = {};
  if (isPatrol(unit) || hours <= 0) return out;
  for (const k of Object.values(kinds)) {
    const rate = k.consumption.perCombatHour ?? 0;
    if (rate <= 0) continue;
    const want =
      Math.max(0, unit.paperStrength) *
      rate *
      disciplineOf(k, unit.disciplines[k.id]).consumption *
      hours;
    const used = Math.min(want, unit.supplies[k.id] ?? 0);
    if (used > 0) out[k.id] = used;
  }
  return out;
}

/** What the rules say a formation must do when it meets the enemy, from its supply. */
export interface ContactSupply {
  /** A level's rule — starving men disengage, and surrender if broken. */
  readonly onContact: ContactRule | null;
  /** At zero morale: a starving formation that is broken surrenders. */
  readonly broken: boolean;
  /** Kinds it has run out of that leave it unable to fight: every contact a disengagement. */
  readonly cannotFight: readonly string[];
}

/**
 * The supply rules that bear on a contact, or null when none do.
 *
 * The campaign layer does not fight battles, so these go to the referee with the contact
 * rather than being acted on: the decision says the division must disengage, or surrenders.
 */
export function contactSupply(kinds: SupplyKinds, unit: Unit): ContactSupply | null {
  if (isPatrol(unit)) return null;
  let onContact: ContactRule | null = null;
  const cannotFight: string[] = [];
  for (const k of Object.values(kinds)) {
    onContact ??= disciplineOf(k, unit.disciplines[k.id]).onContact;
    if (k.onEmpty.kind === 'cannot_fight' && (unit.supplies[k.id] ?? 0) <= 0) cannotFight.push(k.id);
  }
  if (onContact === null && cannotFight.length === 0) return null;
  return { onContact, broken: isBroken(unit), cannotFight };
}
