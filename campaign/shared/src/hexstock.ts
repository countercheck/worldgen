/**
 * What the country can feed: each hex's food, in two tiers, and how much of it is left.
 *
 * The generator already knows how many people work a hex and what share of its yield
 * leaves the farm. Read the other way round, that is two numbers an army cares about:
 *
 * - the **surplus**, what the farms send to market — taking it does no harm;
 * - the **reserve**, what feeds the growers themselves — troops can take it, and taking it
 *   is what ravages the country.
 *
 * Both are soldier-days a day, scaled by `forageYieldMultiplier`. A day's surplus alone
 * is far too little to feed a column, because a foraging party empties the barns rather
 * than taking this morning's milk; the multiplier stands for the barns, and is set so the
 * rules' own test holds (see the calibration in `SUPPLY-PLAN.md`).
 *
 * What is left is the only part that is play state: a share, 0 to 1, of both tiers,
 * held in `CampaignState.hexStock` only for hexes that have been touched.
 */

import type { CampaignConfig } from './config.js';
import { recoveryPerDay } from './calendar.js';
import { key, type HexKey } from './hex.js';
import { exposedHexes } from './recon.js';
import type { CampaignState } from './state.js';
import type { World, WorldHex } from './world.js';

/** Each world's townsfolk by hex, worked out once. */
const townsfolkOf = new WeakMap<World, ReadonlyMap<HexKey, number>>();

function townsfolk(world: World, hex: WorldHex): number {
  let byHex = townsfolkOf.get(world);
  if (byHex === undefined) {
    const m = new Map<HexKey, number>();
    for (const t of world.settlements) m.set(key(t.coord), (m.get(key(t.coord)) ?? 0) + t.population);
    byHex = m;
    townsfolkOf.set(world, byHex);
  }
  return Math.max(0, byHex.get(key(hex.coord)) ?? 0);
}

export interface HexStock {
  /** Soldier-days a day the hex can spare without harm. */
  readonly surplus: number;
  /** Soldier-days a day that feed the growers. Can be taken; taking it ravages. */
  readonly reserve: number;
  /** What is left of both, 0 to 1. One for a hex nobody has foraged. */
  readonly state: number;
}

/** What a hex yields in a day when it is whole, before anyone has touched it. */
export function hexYield(
  world: World,
  cfg: Pick<CampaignConfig, 'forageYieldMultiplier' | 'townForageShare'>,
  hex: WorldHex,
): { readonly surplus: number; readonly reserve: number } {
  const growers = Math.max(0, hex.ruralPopulation);
  const s = world.config.marketableSurplusFraction;
  // The generator sizes the growers at (1 − s) of the yield, so the surplus is the
  // growers' share times s / (1 − s). Everything leaving the farm leaves nobody to count.
  const surplus = s < 1 ? (growers * s) / (1 - s) : 0;
  // A town's households and merchants: reserve only, since none of it was grown here.
  const town = townsfolk(world, hex) * cfg.townForageShare;
  return {
    surplus: surplus * cfg.forageYieldMultiplier,
    reserve: (growers + town) * cfg.forageYieldMultiplier,
  };
}

/** What is left of a hex, 0 to 1. */
export const stockState = (s: Pick<CampaignState, 'hexStock'>, k: HexKey): number =>
  s.hexStock.get(k) ?? 1;

/** A hex's food today. Zero for water, and for a hex off the map. */
export function hexStock(
  world: World,
  cfg: Pick<CampaignConfig, 'forageYieldMultiplier' | 'townForageShare'>,
  s: Pick<CampaignState, 'hexStock'>,
  k: HexKey,
): HexStock {
  const hex = world.hexes.get(k);
  const state = stockState(s, k);
  if (hex === undefined) return { surplus: 0, reserve: 0, state };
  return { ...hexYield(world, cfg, hex), state };
}

export interface Recovery {
  readonly hex: HexKey;
  /** What is left after the day's recovery. One means whole again. */
  readonly state: number;
}

/**
 * What the ravaged country gets back at a midnight.
 *
 * Every hex below whole recovers by the month's rate, except one an army is standing on:
 * farms do not replant under a camp. Sorted by hex so the event it is written into is the
 * same on every replay. Empty when nothing changes — a lean month, or nothing ravaged.
 */
export function recoveries(
  world: World,
  cfg: CampaignConfig,
  s: Pick<CampaignState, 'hexStock' | 'units'>,
  atHours: number,
): Recovery[] {
  const rate = recoveryPerDay(cfg, atHours);
  if (rate <= 0 || s.hexStock.size === 0) return [];

  const stood = new Set<HexKey>();
  // Where the troops are: the column, or every village of an occupation's zone, since the
  // men are quartered in all of them.
  for (const u of s.units.values()) {
    for (const c of exposedHexes(world, cfg, u)) stood.add(key(c));
  }

  const out: Recovery[] = [];
  for (const [k, state] of [...s.hexStock].sort(([a], [b]) => (a < b ? -1 : 1))) {
    if (state >= 1 || stood.has(k)) continue;
    out.push({ hex: k, state: Math.min(1, state + rate) });
  }
  return out;
}
