/**
 * A formation's day of food: it eats, forages, and feels its rations — once a campaign
 * day, at the hour it makes camp, or at midnight for one that made no camp that day.
 *
 * Worked out here, written down by the scheduler as events, and applied by the reducer
 * without a sum of its own — so a change to any rule below cannot rewrite a campaign
 * already played.
 *
 * In order, for every formation that is not a patrol:
 *
 * 0. **Billets.** A formation a town is keeping (see `billets`) is given its food by the
 *    town, and sends no foragers out.
 * 1. **Need.** Each kind used by the day: soldiers × the kind's rate × the ration level.
 *    Double rations is double the mouths, as far as the farms can tell.
 * 2. **Forage.** A formation with the `foraging` trait, in a formation that sends parties
 *    out, forages every hex within its reach of the ground it stands on, asking each in
 *    proportion to what it holds. The surplus of the whole reach is taken first; only what
 *    is still wanted goes to the growers' reserve, unless the campaign forbids it. A hex
 *    two formations reach is shared by what each asked of it.
 * 3. **Ravage.** What came out of a hex's reserve lowers what is left of it, in proportion.
 *    Surplus never does.
 * 4. **Consume.** What foraging did not cover comes out of the pool, down to empty.
 * 5. **Ration effects.** Each kind's level adds its morale and fatigue for the day.
 * 6. **Running low.** A kind that falls below its `lowAt` tonight, having been above it
 *    this morning, goes to the referee's queue.
 *
 * Patrols are left out: twenty troopers live off the country and their parent's wagons,
 * and the rules give them no supply of their own.
 */

import { HOURS_PER_DAY } from './calendar.js';
import type { CampaignConfig } from './config.js';
import { occupied } from './column.js';
import { key, type HexKey } from './hex.js';
import { lookOut } from './recon.js';
import { hexYield, stockState } from './hexstock.js';
import type { CampaignState } from './state.js';
import { disciplineOf, remaining, type SupplyKind } from './supply.js';
import { isPatrol, maxMorale, type Unit } from './unit.js';
import type { World } from './world.js';

/** The one stock a hex holds today. A kind foraging from anything else finds nothing. */
const HEX_FOOD = 'food';

/** What one formation's midnight came to, as the event records it. */
export interface DaySupplied {
  readonly unitId: string;
  /** The campaign day it ate for. Absent when the caller named none. */
  readonly day?: number;
  /** Taken from the formation's own pool, by kind. */
  readonly used: Readonly<Record<string, number>>;
  /** Found on the land, by kind. Already eaten: it never reaches the pool. */
  readonly foraged: Readonly<Record<string, number>>;
  /** Given by the town that keeps it, by kind. Absent when no town does. */
  readonly billeted?: Readonly<Record<string, number>>;
  /** Need neither the land nor the pool could meet, by kind. Absent when there was none. */
  readonly short: Readonly<Record<string, number>>;
  readonly moraleChange: number;
  readonly fatigueChange: number;
}

export interface StockDrawn {
  readonly hex: HexKey;
  /** What is left after tonight's confiscation. */
  readonly state: number;
}

export interface SupplyLow {
  readonly unitId: string;
  readonly kind: string;
  /** In the kind's measure, at the formation's level: days of food. */
  readonly remaining: number;
}

/** Hunger has put a formation on a level, or fed it off one. */
export interface LevelForced {
  readonly unitId: string;
  readonly supply: string;
  /** Forced: the level hunger imposes. Restored: the level it goes back to; null, default. */
  readonly level: string | null;
  readonly forced: boolean;
}

export interface Midnight {
  readonly supplied: readonly DaySupplied[];
  readonly drawn: readonly StockDrawn[];
  readonly low: readonly SupplyLow[];
  /** In the order they happened: each formation's after its day. */
  readonly levels: readonly LevelForced[];
}

type MidnightConfig = Pick<
  CampaignConfig,
  | 'supplyKinds'
  | 'forageReach'
  | 'forageConfiscates'
  | 'forageYieldMultiplier'
  | 'footprint'
  | 'maxMorale'
  | 'garrisonPerResident'
>;

const byDay = (k: SupplyKind): number => k.consumption.perDay ?? 0;

/** Soldiers to feed. Paper strength: the missing and the ill are already off the rolls. */
const mouths = (u: Unit): number => Math.max(0, u.paperStrength);

/**
 * The level a formation means to be on: the one it was ordered to, even while hunger has
 * forced it lower. Undefined: the kind's default.
 */
export function intendedLevel(kind: SupplyKind, u: Unit): string | undefined {
  const forced = u.forcedFrom;
  if (forced !== undefined && Object.hasOwn(forced, kind.id)) return forced[kind.id] ?? undefined;
  return u.disciplines[kind.id];
}

/**
 * What a formation needs of a kind tonight, at the level it means to be on — a starving
 * division still sends its foragers out for a full day's bread.
 */
export function dayNeed(kind: SupplyKind, u: Unit): number {
  return mouths(u) * byDay(kind) * disciplineOf(kind, intendedLevel(kind, u)).consumption;
}

/** Every hex a formation's foraging parties reach, or none if it does not forage. */
export function forageHexes(world: World, cfg: MidnightConfig, u: Unit): HexKey[] {
  if (isPatrol(u) || !u.traits.includes('foraging')) return [];
  const reach = cfg.forageReach[u.formation];
  if (reach === null || reach === undefined || reach < 0) return [];
  const out = new Set<HexKey>();
  for (const c of occupied(u, 'road', cfg.footprint)) {
    // Not across a river nobody can cross: the parties cannot get over to the farms.
    for (const k of lookOut(world, c, reach)) out.add(k);
  }
  return [...out].sort();
}

const byId = (a: Unit, b: Unit): number => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

/** The campaign day an hour falls in: day 0 runs from hour 0 up to hour 24. */
export const dayOf = (hours: number): number => Math.floor(hours / HOURS_PER_DAY);

/**
 * Formations a town is keeping, and the town's hex.
 *
 * A town keeps `garrisonPerResident` soldiers a townsperson. Its posted garrison comes
 * first — a division posted to it and still standing in it, in any formation. Then any
 * formation camped with its head in the town, the earliest camp first: troops quartered
 * on the townspeople for the night. A column marching through, or one in a battle line or
 * spread out in occupation, is not quartered anywhere and forages as usual.
 *
 * Each is kept whole or not at all: one that would take the town past what it can keep
 * goes back to its wagons and its foragers, and the country round the town pays for it.
 */
export function billets(
  world: World,
  cfg: Pick<CampaignConfig, 'garrisonPerResident'>,
  s: Pick<CampaignState, 'postings' | 'units'>,
): Map<string, HexKey> {
  const towns = new Map(world.settlements.map((t) => [key(t.coord), t.population]));
  const headIn = (u: Unit): HexKey | null => {
    const head = u.column[0];
    if (head === undefined) return null;
    const k = key(head);
    return towns.has(k) ? k : null;
  };

  // Garrisons first, by id; then camps, by when they were made, then by id.
  const garrisons: [Unit, HexKey][] = [];
  const camps: [Unit, HexKey][] = [];
  for (const u of [...s.units.values()].sort(byId)) {
    if (isPatrol(u)) continue;
    const at = headIn(u);
    if (at === null) continue;
    // A posting whose division has been moved off the town by hand is not one any more.
    if (s.postings.get(u.id) === at) garrisons.push([u, at]);
    else if (u.formation === 'rest' && u.formationChange == null) camps.push([u, at]);
  }
  camps.sort(([a], [b]) => (a.campSinceHours ?? Infinity) - (b.campSinceHours ?? Infinity));

  const room = new Map<HexKey, number>();
  const out = new Map<string, HexKey>();
  for (const [u, at] of [...garrisons, ...camps]) {
    const left = room.get(at) ?? (towns.get(at) ?? 0) * cfg.garrisonPerResident;
    const mouths = Math.max(0, u.paperStrength);
    if (mouths > left) continue;
    room.set(at, left - mouths);
    out.set(u.id, at);
  }
  return out;
}

/** Which formations to feed, and for which day. */
export interface FeedOptions {
  /**
   * The campaign day being eaten for. A formation that has already eaten for it is left
   * out, and each one fed is marked as having eaten for it. Absent: everyone eats, unmarked.
   */
  readonly day?: number;
  /** Only these formations. Absent: all of them. */
  readonly only?: ReadonlySet<string>;
}

/** A day of food for every formation due one, and what it does to the country. */
export function midnight(
  world: World,
  cfg: MidnightConfig,
  s: CampaignState,
  opts: FeedOptions = {},
): Midnight {
  const kinds = Object.values(cfg.supplyKinds).filter((k) => byDay(k) > 0);
  const { day, only } = opts;
  const units = [...s.units.values()]
    .filter(
      (u) =>
        !isPatrol(u) &&
        (only === undefined || only.has(u.id)) &&
        (day === undefined || (u.fedDay ?? -Infinity) < day),
    )
    .sort(byId);
  const quartered = billets(world, cfg, s);

  // ---- what each hex has -----------------------------------------------------------
  // Only the hex's own food can be found.
  const reach = new Map<string, HexKey[]>();
  const need = new Map<string, number>();
  const tiers = new Map<HexKey, { surplus: number; reserve: number; whole: number; state: number }>();
  for (const u of units) {
    // The town feeds it; its foraging parties stay in.
    if (quartered.has(u.id)) continue;
    const hexes = forageHexes(world, cfg, u).filter((k) => world.hexes.has(k));
    const want = kinds
      .filter((k) => k.forage?.from === HEX_FOOD)
      .reduce((sum, k) => sum + dayNeed(k, u), 0);
    if (hexes.length === 0 || want <= 0) continue;
    reach.set(u.id, hexes);
    need.set(u.id, want);
    for (const k of hexes) {
      if (tiers.has(k)) continue;
      const whole = hexYield(world, cfg, world.hexes.get(k)!);
      const state = stockState(s, k);
      tiers.set(k, {
        surplus: whole.surplus * state,
        reserve: cfg.forageConfiscates ? whole.reserve * state : 0,
        whole: whole.reserve,
        state,
      });
    }
  }

  /**
   * One round of foraging from one tier, and what each formation came back with.
   *
   * Parties go where the food is: a formation asks each hex in its reach in proportion to
   * what that hex holds, not evenly, or a division beside barren ground would ask it for
   * bread while the farms next door went untouched. A hex asked for more than it has gives
   * what it has, shared by what each formation asked.
   */
  const round = (
    tier: 'surplus' | 'reserve',
    wants: ReadonlyMap<string, number>,
  ): { got: Map<string, number>; taken: Map<HexKey, number> } => {
    const asks = new Map<HexKey, Map<string, number>>();
    for (const [unitId, want] of wants) {
      if (want <= 0) continue;
      const hexes = reach.get(unitId)!;
      const total = hexes.reduce((a, k) => a + tiers.get(k)![tier], 0);
      if (total <= 0) continue;
      for (const k of hexes) {
        const has = tiers.get(k)![tier];
        if (has <= 0) continue;
        const row = asks.get(k) ?? new Map<string, number>();
        row.set(unitId, (want * has) / total);
        asks.set(k, row);
      }
    }
    const got = new Map<string, number>();
    const taken = new Map<HexKey, number>();
    for (const [k, row] of [...asks].sort(([a], [b]) => (a < b ? -1 : 1))) {
      const asked = [...row.values()].reduce((a, b) => a + b, 0);
      const gives = Math.min(asked, tiers.get(k)![tier]);
      taken.set(k, gives);
      for (const [unitId, a] of row) got.set(unitId, (got.get(unitId) ?? 0) + (gives * a) / asked);
    }
    return { got, taken };
  };

  // The surplus first, which harms nobody; then, for what is still wanted, the growers'.
  const first = round('surplus', need);
  const stillWanted = new Map([...need].map(([id, n]) => [id, n - (first.got.get(id) ?? 0)]));
  const second = round('reserve', stillWanted);

  const found = new Map<string, number>();
  for (const id of need.keys()) {
    found.set(id, (first.got.get(id) ?? 0) + (second.got.get(id) ?? 0));
  }
  const drawn: StockDrawn[] = [];
  for (const [k, fromReserve] of [...second.taken].sort(([a], [b]) => (a < b ? -1 : 1))) {
    const t = tiers.get(k)!;
    if (fromReserve > 0 && t.whole > 0) {
      drawn.push({ hex: k, state: Math.max(0, t.state - fromReserve / t.whole) });
    }
  }

  // ---- each formation's day -----------------------------------------------------------
  const supplied: DaySupplied[] = [];
  const low: SupplyLow[] = [];
  const levels: LevelForced[] = [];
  for (const u of units) {
    const used: Record<string, number> = {};
    const foraged: Record<string, number> = {};
    const billeted: Record<string, number> = {};
    const short: Record<string, number> = {};
    const inTown = quartered.has(u.id);
    let moraleChange = 0;
    let fatigueChange = 0;

    // A formation's forage is shared across its foraged kinds by need, in the order they
    // are registered. With food the only one, that is all of it.
    let land = found.get(u.id) ?? 0;
    for (const kind of kinds) {
      const need = dayNeed(kind, u);
      // A town gives what its own country grows, and nothing else.
      const fromTown = inTown && kind.forage?.from === HEX_FOOD ? need : 0;
      const fromLand = kind.forage?.from === HEX_FOOD ? Math.min(need - fromTown, land) : 0;
      land -= fromLand;
      const pool = u.supplies[kind.id] ?? 0;
      const fromPool = Math.min(pool, need - fromTown - fromLand);
      if (fromTown > 0) billeted[kind.id] = fromTown;
      if (fromLand > 0) foraged[kind.id] = fromLand;
      if (fromPool > 0) used[kind.id] = fromPool;
      const unmet = need - fromTown - fromLand - fromPool;
      if (unmet > 1e-9) short[kind.id] = unmet;

      // The empty rule. A kind that forces a level when it runs out does so the night the
      // formation could not be fed in full, and lifts it the first night it can be.
      const rule = kind.onEmpty.kind === 'force_discipline' ? kind.onEmpty.level : null;
      const forced = u.forcedFrom !== undefined && Object.hasOwn(u.forcedFrom, kind.id);
      let level = u.disciplines[kind.id];
      if (rule !== null && byDay(kind) > 0) {
        if (unmet > 1e-9 && !forced) {
          levels.push({ unitId: u.id, supply: kind.id, level: rule, forced: true });
          level = rule;
        } else if (unmet <= 1e-9 && forced) {
          const back = intendedLevel(kind, u) ?? null;
          levels.push({ unitId: u.id, supply: kind.id, level: back, forced: false });
          level = back ?? undefined;
        }
      }
      const d = disciplineOf(kind, level);
      moraleChange += d.moralePerDay;
      fatigueChange += d.fatiguePerDay;

      if (kind.lowAt !== undefined) {
        const before = remaining(kind, pool, mouths(u), level);
        const after = remaining(kind, pool - fromPool, mouths(u), level);
        if (before >= kind.lowAt && after < kind.lowAt) {
          low.push({ unitId: u.id, kind: kind.id, remaining: after });
        }
      }
    }

    // Morale climbs to the ceiling and never past it, nor back down to it; it falls to zero
    // and no further. Fatigue stays inside the table.
    const ceiling = maxMorale(u, cfg.maxMorale);
    const morale =
      moraleChange > 0
        ? Math.max(0, Math.min(moraleChange, ceiling - u.morale))
        : Math.max(moraleChange, -u.morale);
    const fatigue = Math.max(-u.fatigue, Math.min(fatigueChange, 100 - u.fatigue));

    // A day with nothing in it is still written down when it marks the formation fed, or it
    // would eat again at midnight.
    if (
      day === undefined &&
      Object.keys(used).length === 0 &&
      Object.keys(foraged).length === 0 &&
      Object.keys(billeted).length === 0 &&
      Object.keys(short).length === 0 &&
      morale === 0 &&
      fatigue === 0
    ) {
      continue;
    }
    supplied.push({
      unitId: u.id,
      ...(day === undefined ? {} : { day }),
      used,
      foraged,
      ...(Object.keys(billeted).length > 0 ? { billeted } : {}),
      short,
      moraleChange: morale,
      fatigueChange: fatigue,
    });
  }

  return { supplied, drawn, low, levels };
}
