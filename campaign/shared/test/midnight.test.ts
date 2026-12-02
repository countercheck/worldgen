/**
 * Midnight: eating, foraging, and what it costs the country.
 *
 * The ground is uniform farmland so what differs between cases is the formation and the
 * rule, not the map. Assertions are about shape — who feeds better, what ravages, what is
 * conserved — rather than the multiplier's current value, which calibration will move.
 */

import { readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';

import { DEFAULT_CONFIG, type CampaignConfig } from '../src/config.js';
import type { EventPayload } from '../src/events.js';
import { key, type Hex, type HexKey } from '../src/hex.js';
import { hexYield } from '../src/hexstock.js';
import { forageHexes, midnight } from '../src/midnight.js';
import { advance } from '../src/scheduler.js';
import { EMPTY_STATE, reduce, type CampaignState } from '../src/state.js';
import type { Formation, Unit } from '../src/unit.js';
import { isWater, parseWorld, type World, type WorldHex } from '../src/world.js';

const cfg = DEFAULT_CONFIG;

function farmland(ruralPopulation: number, size = 60): World {
  const hexes = new Map<HexKey, WorldHex>();
  for (let q = 0; q < size; q++) {
    for (let r = 0; r < size; r++) {
      const coord = { q, r };
      hexes.set(key(coord), {
        coord,
        elevation: 100,
        slope: 0,
        relief: 0,
        terrainClass: 'land',
        landCover: 'open',
        biome: 'grassland',
        riverFlow: 0,
        catchmentKm2: 0,
        ruralPopulation,
        settlementName: null,
        tags: new Set<string>(),
        roadConnections: [],
      });
    }
  }
  return {
    schemaVersion: '2.0',
    seed: 1,
    width: size,
    height: size,
    layout: 'axial',
    hexes,
    rivers: [],
    riverSides: new Map(),
    riverCorners: new Map(),
    settlements: [],
    roadEdges: new Map(),
    seaEdges: new Map(),
    ferries: [],
    config: {
      navigableMinDischarge: 60000,
      runoffMm: 800,
      fordMaxCatchmentKm2: 60,
      crossingReliefM: 60,
      meanPrecipMm: 800,
      model: 'organic',
      marketableSurplusFraction: 0.4,
    },
  };
}

/** A road running east from `at`, `n` hexes long. */
const road = (at: Hex, n: number): Hex[] =>
  Array.from({ length: n }, (_, i) => ({ q: at.q - i, r: at.r }));

function division(id: string, opts: Partial<Unit> = {}): Unit {
  const strength = opts.paperStrength ?? 10000;
  return {
    id,
    name: id,
    faction: 'red',
    kind: 'infantry',
    paperStrength: strength,
    fatigue: 0,
    experience: 0,
    morale: 20,
    supplies: { food: 7 * strength, equipment: 20 * strength },
    supplyCaps: {},
    disciplines: {},
    guns: 0,
    marchSpeedKmh: 3,
    spacingM: 0.5,
    spacingMultiplier: 1,
    traits: ['foraging'],
    formation: 'march',
    formationChange: null,
    // Ten thousand at half a metre is five kilometres: five hexes of road.
    column: road({ q: 30, r: 30 }, 5),
    hoursMarchedToday: 0,
    corps: null,
    parentUnitId: null,
    ...opts,
  };
}

const stateOf = (units: Unit[], extra: Partial<CampaignState> = {}): CampaignState => ({
  ...EMPTY_STATE,
  clockHours: 6,
  nextSeq: 1,
  units: new Map(units.map((u) => [u.id, u])),
  ...extra,
});

const fold = (s: CampaignState, payloads: readonly EventPayload[]): CampaignState =>
  payloads.reduce(
    (acc, payload) =>
      reduce(acc, {
        seq: acc.nextSeq,
        clockHours: acc.clockHours,
        actor: { kind: 'referee' },
        payload,
        forced: false,
        strictness: 'strict',
        bypassed: [],
      }),
    s,
  );

const foragedBy = (w: World, c: CampaignConfig, u: Unit): number =>
  midnight(w, c, stateOf([u])).supplied.find((d) => d.unitId === u.id)?.foraged.food ?? 0;

const clean = { next: () => 0.9, int: () => 5, d6: () => 6, pool: (n: number) => Array(n).fill(6) };

describe('eating', () => {
  const poor = farmland(0);

  it('eats a day of food a man from the wagons when the land gives nothing', () => {
    const u = division('d');
    const day = midnight(poor, cfg, stateOf([u])).supplied[0]!;
    expect(day.used.food).toBe(10000);
    expect(day.foraged).toEqual({});
    // Equipment is not used by the day.
    expect(day.used.equipment).toBeUndefined();
  });

  it('raises no running-low warning the night hunger puts it on starving', () => {
    // Half a day left: it was already low this morning, and starving is its own news.
    const night = midnight(poor, cfg, stateOf([division('d', { supplies: { food: 5000 } })]));
    expect(night.levels.map((l) => l.level)).toEqual(['starving']);
    expect(night.low).toEqual([]);
  });

  it('eats half as much on half rations, and minds it', () => {
    const u = division('d', { disciplines: { food: 'half' } });
    const day = midnight(poor, cfg, stateOf([u])).supplied[0]!;
    expect(day.used.food).toBe(5000);
    expect(day.moraleChange).toBe(cfg.supplyKinds.food!.disciplines.half!.moralePerDay);
  });

  it('cheers up on generous rations, but never past the ceiling', () => {
    const at = (morale: number) =>
      midnight(poor, cfg, stateOf([division('d', { morale, disciplines: { food: 'generous' } })]))
        .supplied[0]!.moraleChange;
    expect(at(10)).toBe(2);
    expect(at(29)).toBe(1);
    expect(at(40)).toBe(0);
  });

  it('empties the wagons and no further, and says how much went unmet', () => {
    const u = division('d', { supplies: { food: 3000 } });
    const after = fold(stateOf([u]), [
      { kind: 'day_supplied', ...midnight(poor, cfg, stateOf([u])).supplied[0]! },
    ]);
    expect(after.units.get('d')!.supplies.food).toBe(0);
    expect(midnight(poor, cfg, stateOf([u])).supplied[0]!.short.food).toBe(7000);
  });

  it('leaves a patrol out', () => {
    const patrol = division('p', { kind: 'cavalry', paperStrength: 20, parentUnitId: 'd' });
    const ids = midnight(poor, cfg, stateOf([patrol])).supplied.map((d) => d.unitId);
    expect(ids).not.toContain('p');
  });
});

describe('foraging', () => {
  // Thin country, so no formation here is fully fed and reach shows in what it finds.
  const thin = farmland(3);
  const at = (formation: Formation, column: Hex[]) => division('d', { formation, column });
  const marching = at('march', road({ q: 30, r: 30 }, 5));
  const resting = at('rest', [{ q: 30, r: 30 }]);
  const occupying = at('occupation', [{ q: 30, r: 30 }]);

  it('feeds best in occupation, and about as well on the march as at rest', () => {
    const march = foragedBy(thin, cfg, marching);
    const rest = foragedBy(thin, cfg, resting);
    const occupation = foragedBy(thin, cfg, occupying);
    expect(march).toBeGreaterThan(0);
    expect(occupation).toBeGreaterThan(2 * Math.max(march, rest));
    expect(rest / march).toBeGreaterThan(0.5);
    expect(rest / march).toBeLessThan(2);
  });

  it('reaches as far as config says, and not at all in battle', () => {
    expect(forageHexes(thin, cfg, occupying)).toHaveLength(37);
    expect(forageHexes(thin, cfg, resting)).toHaveLength(7);
    expect(forageHexes(thin, cfg, at('battle', [{ q: 30, r: 30 }]))).toEqual([]);
  });

  it('forages on the march and at rest only with the trait', () => {
    expect(foragedBy(thin, cfg, division('d', { traits: [] }))).toBe(0);
    expect(forageHexes(thin, cfg, { ...resting, traits: [] })).toEqual([]);
  });

  it('forages in occupation without the trait, as far as with it', () => {
    const untrained = { ...occupying, traits: [] };
    expect(forageHexes(thin, cfg, untrained)).toEqual(forageHexes(thin, cfg, occupying));
    expect(foragedBy(thin, cfg, untrained)).toBeCloseTo(foragedBy(thin, cfg, occupying));
  });

  it('takes from the land before the wagons, and never more than the day needs', () => {
    const rich = farmland(5000);
    const day = midnight(rich, cfg, stateOf([marching])).supplied[0]!;
    expect(day.foraged.food).toBeCloseTo(10000);
    expect(day.used.food ?? 0).toBe(0);
  });

  it('shares a hex between formations by what each asks of it', () => {
    // Two divisions on the same five hexes, one twice the size of the other.
    const big = division('a', { paperStrength: 20000 });
    const small = division('b', { paperStrength: 10000 });
    const night = midnight(thin, cfg, stateOf([big, small]));
    const got = Object.fromEntries(night.supplied.map((d) => [d.unitId, d.foraged.food ?? 0]));
    expect(got.a! / got.b!).toBeCloseTo(2);
  });
});

describe('foraging on a generated map', () => {
  const real = parseWorld(
    JSON.parse(readFileSync(new URL('./fixtures/world-32x32.json', import.meta.url), 'utf8')),
  );

  it('never feeds worse in occupation than at rest on the same spot, however uneven the farms', () => {
    // Parties go where the food is, so a wider reach can only add to what is found. Spread
    // evenly, a reach that took in barren ground would ask it for bread and find less.
    const spots = [...real.hexes.values()].filter((h) => !isWater(h) && h.ruralPopulation > 0);
    expect(spots.length).toBeGreaterThan(50);
    for (const h of spots) {
      const at = (formation: Formation) =>
        foragedBy(real, cfg, division('d', { formation, column: [h.coord] }));
      expect(at('occupation'), `${h.coord.q},${h.coord.r}`).toBeGreaterThanOrEqual(at('rest') - 1e-6);
    }
  });
});

/**
 * The calibration of `forageYieldMultiplier`, against the rules' forage table: a day's food
 * is ten points, and a division foraging in friendly rich country finds ten a day, in poor
 * country one. A formation forages when it makes camp, so the test is a division camped,
 * finding food without confiscating any — friendly country pays from its surplus.
 *
 * Rich is the best tenth of the map's ground for it, poor the worst quarter. Measured on
 * three organic worlds (32, 64 and 96 hexes a side), the best tenth gave 4.2–4.8% of a day
 * per unit of multiplier, so 24 holds the rule on all three.
 */
describe('the rules’ forage table, on a generated map', () => {
  const real = parseWorld(
    JSON.parse(readFileSync(new URL('./fixtures/world-32x32.json', import.meta.url), 'utf8')),
  );
  const men = 8000;
  const friendly = { ...cfg, forageConfiscates: false };
  const camped = (h: Hex) => division('d', { paperStrength: men, formation: 'rest', column: [h] });
  const ranked = [...real.hexes.values()]
    .filter((h) => !isWater(h))
    .map((h) => ({ h, day: foragedBy(real, friendly, camped(h.coord)) / men }))
    .sort((a, b) => a.day - b.day);
  const at = (p: number) => ranked[Math.floor(p * ranked.length)]!;

  it('feeds a division camped in rich country its whole day from the surplus', () => {
    expect(at(0.9).day).toBeCloseTo(1, 9);
  });

  it('feeds one in poor country nearer a tenth than a day', () => {
    expect(at(0.25).day).toBeLessThan(0.25);
  });

  it('does not feed one in middling country in full', () => {
    expect(at(0.5).day).toBeLessThan(1);
  });

  it('takes nothing of the growers’ own in rich country, even where it may', () => {
    expect(midnight(real, cfg, stateOf([camped(at(0.9).h.coord)])).drawn).toEqual([]);
  });
});

describe('what foraging costs the country', () => {
  const hex = (w: World) => w.hexes.get(key({ q: 30, r: 30 }))!;

  it('takes only the surplus harmlessly', () => {
    // A small detachment in rich country: its need is well under one hex's surplus.
    const w = farmland(5000);
    const u = division('d', { paperStrength: 4000, column: [{ q: 30, r: 30 }] });
    expect(hexYield(w, cfg, hex(w)).surplus).toBeGreaterThan(4000);
    expect(midnight(w, cfg, stateOf([u])).drawn).toEqual([]);
  });

  it('ravages a hex whose growers it has to take from', () => {
    const w = farmland(20);
    const night = midnight(w, cfg, stateOf([division('d')]));
    expect(night.drawn.length).toBeGreaterThan(0);
    for (const d of night.drawn) {
      expect(d.state).toBeGreaterThanOrEqual(0);
      expect(d.state).toBeLessThan(1);
    }
  });

  it('finds less and ravages nothing where confiscation is forbidden', () => {
    const w = farmland(20);
    const lawful = { ...cfg, forageConfiscates: false };
    expect(midnight(w, lawful, stateOf([division('d')])).drawn).toEqual([]);
    expect(foragedBy(w, lawful, division('d'))).toBeLessThan(foragedBy(w, cfg, division('d')));
  });

  it('finds less tomorrow in country it ravaged today', () => {
    const w = farmland(20);
    const s = stateOf([division('d')]);
    const night = midnight(w, cfg, s);
    const after = fold(s, [{ kind: 'hex_stock_drawn', hexes: night.drawn }]);
    const tomorrow = midnight(w, cfg, after).supplied[0]!.foraged.food ?? 0;
    expect(tomorrow).toBeLessThan(night.supplied[0]!.foraged.food!);
  });

  it('never finds more than the land and the wagons hold', () => {
    // Conservation: what was found plus what was used plus what went short is the need.
    const w = farmland(20);
    for (const d of midnight(w, cfg, stateOf([division('d')])).supplied) {
      expect((d.foraged.food ?? 0) + (d.used.food ?? 0) + (d.short.food ?? 0)).toBeCloseTo(10000);
    }
  });
});

describe('midnight on the clock', () => {
  const w = farmland(20);

  it('feeds every formation once a night', () => {
    const { payloads } = advance(stateOf([division('a'), division('b')]), w, cfg, clean, { hours: 48 });
    const fed = payloads.filter((p) => p.kind === 'day_supplied').map((p) => p.kind === 'day_supplied' && p.unitId);
    expect(fed).toEqual(['a', 'b', 'a', 'b']);
  });

  it('tells the referee once, the night a division falls under two days of food', () => {
    // Three days in the wagons and nothing on the land: under two after the first night.
    const u = division('d', { supplies: { food: 30000 } });
    const { payloads } = advance(stateOf([u]), farmland(0), cfg, clean, { hours: 48 });
    const raised = payloads.filter((p) => p.kind === 'decision_raised');
    expect(raised).toHaveLength(1);
    expect(raised[0]).toMatchObject({
      decision: { trigger: 'supply_low', unitId: 'd', context: { kind: 'food' } },
    });
  });

  it('comes out the same from the same log', () => {
    const s = stateOf([division('a'), division('b', { formation: 'occupation', column: [{ q: 40, r: 40 }] })]);
    const one = advance(s, w, cfg, clean, { hours: 72 }).payloads;
    const two = advance(s, w, cfg, clean, { hours: 72 }).payloads;
    expect(two).toEqual(one);
    expect(fold(s, two)).toEqual(fold(s, one));
  });
});
