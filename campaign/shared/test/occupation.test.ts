/**
 * Occupation and garrisons: a division spread through the villages, and one kept by a town.
 */

import { describe, expect, it } from 'vitest';

import { DEFAULT_CONFIG } from '../src/config.js';
import { formationsTouch } from '../src/despatch.js';
import { apply, type Command } from '../src/engine.js';
import type { EventPayload } from '../src/events.js';
import { distance, key, type Hex, type HexKey } from '../src/hex.js';
import { billets, midnight } from '../src/midnight.js';
import { exposedHexes, reconZone, spottedBy } from '../src/recon.js';
import { EMPTY_STATE, reduce, type CampaignState } from '../src/state.js';
import type { Formation, Trait, Unit } from '../src/unit.js';
import type { Settlement, World, WorldHex } from '../src/world.js';

const cfg = DEFAULT_CONFIG;
const TOWN: Hex = { q: 10, r: 10 };

function country(townPopulation: number, size = 30): World {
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
        ruralPopulation: 0,
        settlementName: key(coord) === key(TOWN) ? 'Ligny' : null,
        tags: new Set<string>(),
        roadConnections: [],
      });
    }
  }
  const town: Settlement = {
    coord: TOWN,
    tier: 'town',
    role: 'market',
    population: townPopulation,
    name: 'Ligny',
    culture: '',
    etymology: '',
  };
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
    settlements: [town],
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

function division(
  id: string,
  at: Hex,
  formation: Formation = 'rest',
  opts: Partial<Unit> = {},
  traits: Trait[] = [],
): Unit {
  return {
    id,
    name: id,
    faction: 'red',
    kind: 'infantry',
    paperStrength: 6000,
    fatigue: 0,
    experience: 0,
    morale: 20,
    supplies: { food: 42000, equipment: 120000 },
    supplyCaps: {},
    disciplines: {},
    guns: 0,
    marchSpeedKmh: 3,
    spacingM: 0.5,
    spacingMultiplier: 1,
    traits,
    formation,
    formationChange: null,
    column: [at],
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

describe('an occupying division', () => {
  const w = country(0);
  const at = { q: 15, r: 15 };
  const zone = (cfg.forageReach.occupation ?? 0);
  const enemyAt = (d: number) => division('blue', { q: 15 + d, r: 15 }, 'march', { faction: 'blue' });

  it('sees to the edge of its zone, where a column on the same spot sees one hex', () => {
    const edge = { q: 15 + zone, r: 15 };
    expect(reconZone(w, cfg, division('red', at, 'occupation')).has(key(edge))).toBe(true);
    expect(reconZone(w, cfg, division('red', at, 'rest')).has(key(edge))).toBe(false);
    expect(reconZone(w, cfg, division('red', at, 'occupation')).has(key({ q: 16 + zone, r: 15 }))).toBe(
      false,
    );
  });

  it('sees a hex beyond the edge with scouts', () => {
    const scouting = division('red', at, 'occupation', {}, ['scout']);
    expect(reconZone(w, cfg, scouting).has(key({ q: 16 + zone, r: 15 }))).toBe(true);
  });

  it('is found by an enemy entering any hex of its zone, and not from beyond it', () => {
    const red = division('red', at, 'occupation');
    // An enemy column sees a hex about it, so it finds the zone a hex before it enters.
    const found = (d: number) => spottedBy(stateOf([red, enemyAt(d)]), w, cfg, enemyAt(d)).has('red');
    expect(found(zone)).toBe(true);
    expect(found(zone + 1)).toBe(true);
    expect(found(zone + 2)).toBe(false);
    // Out of occupation, the same division is only found from next door.
    const resting = division('red', at, 'rest');
    expect(spottedBy(stateOf([resting, enemyAt(zone)]), w, cfg, enemyAt(zone)).has('red')).toBe(false);
  });

  it('is quartered across the whole zone', () => {
    const hexes = exposedHexes(w, cfg, division('red', at, 'occupation'));
    expect(hexes).toHaveLength(37);
    for (const h of hexes) expect(distance(h, at)).toBeLessThanOrEqual(zone);
  });

  it('passes paper by hand only at headquarters, as any formation does', () => {
    const red = division('red', at, 'occupation');
    expect(formationsTouch(red, division('friend', { q: 16, r: 15 }), cfg.footprint)).toBe(true);
    expect(formationsTouch(red, division('friend', { q: 15 + zone, r: 15 }), cfg.footprint)).toBe(false);
  });
});

describe('a garrison', () => {
  const run = (cmd: Command, s: CampaignState, w: World, force = false) =>
    apply(cmd, s, w, 'strict', { cfg, force });

  it('is posted only in a town', () => {
    const w = country(20000);
    expect(run({ kind: 'post_garrison', unitId: 'd' }, stateOf([division('d', TOWN)]), w).ok).toBe(true);
    expect(run({ kind: 'post_garrison', unitId: 'd' }, stateOf([division('d', { q: 3, r: 3 })]), w).ok).toBe(
      false,
    );
  });

  it('is a division: anything smaller is a picket, unless the referee insists', () => {
    const w = country(20000);
    const hq = stateOf([division('d', TOWN, 'rest', { kind: 'hq' })]);
    expect(run({ kind: 'post_garrison', unitId: 'd' }, hq, w).ok).toBe(false);
    expect(run({ kind: 'post_garrison', unitId: 'd' }, hq, w, true).ok).toBe(true);
  });

  it('costs its own wagons nothing while the town can keep it', () => {
    const w = country(20000);
    const s = run({ kind: 'post_garrison', unitId: 'd' }, stateOf([division('d', TOWN, 'occupation')]), w).state;
    expect(s.postings.get('d')).toBe(key(TOWN));
    const day = midnight(w, cfg, s).supplied.find((d) => d.unitId === 'd')!;
    expect(day.used.food).toBeUndefined();
    expect(day.foraged).toEqual({});
    expect(day.billeted?.food).toBe(6000);
  });

  it('counts against the town with every other garrison; the one past it eats its own', () => {
    // Twenty thousand people keep ten thousand soldiers; two divisions of six are twelve.
    const w = country(20000);
    let s = stateOf([division('a', TOWN, 'occupation'), division('b', TOWN, 'occupation')]);
    s = run({ kind: 'post_garrison', unitId: 'a' }, s, w).state;
    s = run({ kind: 'post_garrison', unitId: 'b' }, s, w).state;
    expect([...billets(w, cfg, s).keys()]).toEqual(['a']);
    const used = midnight(w, cfg, s).supplied.map((d) => [d.unitId, d.used.food ?? 0]);
    expect(used).toEqual([
      ['a', 0],
      ['b', 6000],
    ]);
  });

  it('ends its posting when marched out, and the log says so', () => {
    const w = country(20000);
    const s = run({ kind: 'post_garrison', unitId: 'd' }, stateOf([division('d', TOWN)]), w).state;
    const out = run({ kind: 'set_task', unitId: 'd', destination: { q: 14, r: 10 } }, s, w);
    expect(out.events.map((e) => e.payload.kind)).toEqual(['garrison_recalled', 'task_set']);
    expect(out.state.postings.size).toBe(0);
  });

  it('is not kept by the town once moved off it by hand', () => {
    const w = country(20000);
    const moved = stateOf([division('d', { q: 12, r: 10 })], { postings: new Map([['d', key(TOWN)]]) });
    expect(billets(w, cfg, moved).size).toBe(0);
  });

  it('can be recalled, but only if posted', () => {
    const w = country(20000);
    const s = run({ kind: 'post_garrison', unitId: 'd' }, stateOf([division('d', TOWN)]), w).state;
    expect(run({ kind: 'recall_garrison', unitId: 'd' }, s, w).state.postings.size).toBe(0);
    expect(run({ kind: 'recall_garrison', unitId: 'd' }, stateOf([division('d', TOWN)]), w).ok).toBe(false);
  });

  it('reads an old log’s garrison as an infantry division posted where it was raised', () => {
    const old = { ...division('g', TOWN), kind: 'garrison' } as unknown as Unit;
    const s = fold(stateOf([]), [{ kind: 'unit_added', unit: old }]);
    expect(s.units.get('g')!.kind).toBe('infantry');
    expect(s.postings.get('g')).toBe(key(TOWN));
  });
});

describe('troops quartered in a town', () => {
  it('are fed by it while camped there, and send no foragers out', () => {
    const w = country(20000);
    const s = stateOf([division('d', TOWN, 'rest', {}, ['foraging'])]);
    const night = midnight(w, cfg, s);
    expect(night.supplied[0]!.billeted?.food).toBe(6000);
    expect(night.supplied[0]!.foraged).toEqual({});
    expect(night.drawn).toEqual([]);
  });

  it('are not quartered while marching through, in a battle line, or spread in occupation', () => {
    const w = country(20000);
    for (const f of ['march', 'battle', 'occupation'] as const) {
      expect(billets(w, cfg, stateOf([division('d', TOWN, f)])).size).toBe(0);
    }
    // Still building the camp is not camped.
    const building = division('d', TOWN, 'march', {
      formationChange: { to: 'rest', completesAtHours: 9 },
    });
    expect(billets(w, cfg, stateOf([building])).size).toBe(0);
  });

  it('come after the garrison, and the earliest camp first, while there is room', () => {
    // Ten thousand soldiers' room: the garrison's six, then whoever camped first.
    const w = country(20000);
    const s = stateOf(
      [
        division('garrison', TOWN, 'occupation'),
        division('early', TOWN, 'rest', { paperStrength: 4000, campSinceHours: 2 }),
        division('a-late', TOWN, 'rest', { paperStrength: 4000, campSinceHours: 5 }),
      ],
      { postings: new Map([['garrison', key(TOWN)]]) },
    );
    expect([...billets(w, cfg, s).keys()].sort()).toEqual(['early', 'garrison']);
  });

  it('are kept whole or not at all: a division too big for the town eats its own', () => {
    const w = country(4000);
    expect(billets(w, cfg, stateOf([division('d', TOWN)])).size).toBe(0);
  });
});

describe('eating once a day', () => {
  it('leaves out a formation that has eaten for the day, and marks the one it feeds', () => {
    const w = country(0);
    const fed = division('fed', { q: 3, r: 3 }, 'march', { fedDay: 4 });
    const hungry = division('hungry', { q: 5, r: 5 }, 'march', { fedDay: 3 });
    const night = midnight(w, cfg, stateOf([fed, hungry]), { day: 4 });
    expect(night.supplied.map((d) => [d.unitId, d.day])).toEqual([['hungry', 4]]);
    const after = fold(stateOf([fed, hungry]), night.supplied.map((d) => ({ kind: 'day_supplied', ...d })));
    expect(after.units.get('hungry')!.fedDay).toBe(4);
  });

  it('feeds only the formations it is asked to', () => {
    const w = country(0);
    const s = stateOf([division('a', { q: 3, r: 3 }), division('b', { q: 5, r: 5 })]);
    expect(midnight(w, cfg, s, { day: 0, only: new Set(['b']) }).supplied.map((d) => d.unitId)).toEqual(['b']);
  });
});
