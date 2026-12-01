/**
 * Despatches: what a sender is shown, and what they must never be.
 *
 * The assertions here are about *shape* rather than about riding — the scheduler's tests
 * cover the ride. What matters in this file is that the copy a commander receives is
 * built rather than filtered, so that a field added to `Despatch` tomorrow does not
 * silently appear in an outbox.
 */

import { describe, expect, it } from 'vitest';

import type { Commander } from '../src/commander.js';
import {
  addresseeCopy,
  addresseesOf,
  captorCopy,
  courierStepHours,
  deliveredAt,
  formationsTouch,
  inSight,
  mayWriteTo,
  normaliseDespatch,
  planRide,
  ridePath,
  senderCopy,
  type Despatch,
} from '../src/despatch.js';
import { DEFAULT_CONFIG } from '../src/config.js';
import { EMPTY_STATE, type CampaignState } from '../src/state.js';
import { key, sideBetween, sideId, type Hex, type HexKey } from '../src/hex.js';
import { reportOf, type Unit } from '../src/unit.js';
import { edgeKey, type World, type WorldHex } from '../src/world.js';

const cfg = DEFAULT_CONFIG;

function flatWorld(size = 20): World {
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

const world = flatWorld();

const despatch = (over: Partial<Despatch> = {}): Despatch => ({
  id: 'd1',
  from: 'ney',
  to: 'kellermann',
  faction: 'red',
  sentAtHours: 4,
  body: { text: 'Move on Quatre Bras with all speed.' },
  via: [],
  forwardedFrom: null,
  route: [
    { q: 1, r: 1 },
    { q: 2, r: 1 },
    { q: 3, r: 1 },
  ],
  progress: 1,
  fate: { kind: 'in_transit' },
  handed: false,
  ...over,
});

function unit(id: string, faction: string, column: Hex[], paperStrength = 4000): Unit {
  return {
    id,
    name: id,
    faction,
    kind: 'infantry',
    paperStrength,
    fatigue: 0,
    experience: 0,
    morale: 30,
    supplies: {},
    supplyCaps: {},
    disciplines: {},
    guns: 0,
    marchSpeedKmh: 3,
    spacingM: 0.5,
    spacingMultiplier: 1,
    traits: [],
    formation: 'march',
    column,
    hoursMarchedToday: 0,
    corps: null,
    parentUnitId: null,
  };
}

describe('what a sender is shown', () => {
  it('carries no route, no fate, and no progress', () => {
    const copy = senderCopy(despatch());
    expect(Object.keys(copy).sort()).toEqual(['body', 'handed', 'id', 'sentAtHours', 'to', 'via']);
  });

  it('shows their own waypoints, which they chose themselves', () => {
    const via = [{ q: 9, r: 9 }];
    expect(senderCopy(despatch({ via })).via).toEqual(via);
  });

  it('says nothing different when the rider was captured', () => {
    const taken = despatch({
      fate: { kind: 'captured', by: 'blue', atHours: 6, dice: [1, 1] },
    });
    // The whole mechanic in one assertion: a commander whose order was read by the enemy
    // sees precisely what they saw the moment they sent it.
    expect(senderCopy(taken)).toEqual(senderCopy(despatch()));
  });

  it('says nothing different when it arrived, either', () => {
    // No acknowledgement comes back on its own. They learn it arrived when somebody
    // writes back, on another rider.
    const arrived = despatch({ fate: { kind: 'delivered', atHours: 9 } });
    expect(senderCopy(arrived)).toEqual(senderCopy(despatch()));
  });
});

describe('what an addressee is shown', () => {
  it('leads with the hour it describes, not the hour it arrived', () => {
    const arrived = despatch({ fate: { kind: 'delivered', atHours: 11 } });
    const copy = addresseeCopy(arrived);
    expect(copy.sentAtHours).toBe(4);
    expect(copy.receivedAtHours).toBe(11);
  });

  it('carries no route either: the ride is the referee’s business', () => {
    const arrived = despatch({ fate: { kind: 'delivered', atHours: 11 } });
    expect('route' in addresseeCopy(arrived)).toBe(false);
  });
});

describe('a captor', () => {
  it('reads the body and knows when they took it', () => {
    const taken = despatch({
      fate: { kind: 'captured', by: 'blue', atHours: 6, dice: [1, 1] },
    });
    const copy = captorCopy(taken);
    expect(copy.body.text).toContain('Quatre Bras');
    expect(copy.capturedAtHours).toBe(6);
    // Not the route: knowing where the rider was going is knowing where the addressee
    // stands, which is the one thing capture must not hand over for free.
    expect('route' in copy).toBe(false);
  });

  it('reads where the sender stood, and not their returns', () => {
    // A despatch carries the sender's own report whether or not they thought to attach one.
    // Taken off a rider it is worth exactly what a good sighting is worth — a position,
    // an hour, and the size of the thing — and no more. The engine's id for the formation
    // is the correlation key these rules make a player buy with a patrol, and the returns
    // are the order of battle the module comment says a capture is not.
    const taken = despatch({
      fate: { kind: 'captured', by: 'blue', atHours: 6, dice: [1, 1] },
      body: {
        text: 'Move on Quatre Bras with all speed.',
        unitReport: reportOf(unit('red-1', 'red', [{ q: 5, r: 5 }], 4210), 4),
      },
    });

    const report = captorCopy(taken).body.unitReport as Record<string, unknown>;
    expect(report['head']).toEqual({ q: 5, r: 5 });
    expect(report['atHours']).toBe(4);
    expect(report['echelon']).toBe('division');
    for (const forbidden of ['unitId', 'paperStrength', 'fatigue', 'supplies', 'formation']) {
      expect(forbidden in report).toBe(false);
    }
  });

  it('leaves their own side’s report intact for the commanders entitled to it', () => {
    const arrived = despatch({
      fate: { kind: 'delivered', atHours: 11 },
      body: { unitReport: reportOf(unit('red-1', 'red', [{ q: 5, r: 5 }], 4210), 4) },
    });
    // The addressee is being written to by their own subordinate: the point of the paper is
    // that it tells them where III Corps is and what state it is in.
    const report = addresseeCopy(arrived).body.unitReport as Record<string, unknown>;
    expect(report['unitId']).toBe('red-1');
    expect(report['paperStrength']).toBe(4210);
  });
});

describe('delivery', () => {
  it('reads a delivery hour off a fate, and null off anything else', () => {
    const arrived = despatch({ fate: { kind: 'delivered', atHours: 9 } });
    expect(deliveredAt(arrived)).toBe(9);
    expect(deliveredAt(despatch())).toBeNull();
  });
});

describe('a despatch from an older log', () => {
  it('loses the kind and the reply it was stored with, and nothing else', () => {
    const old = { ...despatch(), kind: 'acknowledgement', inReplyTo: 'd0' } as Despatch;
    const now = normaliseDespatch(old);
    expect('kind' in now).toBe(false);
    expect('inReplyTo' in now).toBe(false);
    expect(now).toEqual(despatch());
  });

  it('leaves a despatch written today exactly as it was', () => {
    expect(normaliseDespatch(despatch())).toEqual(despatch());
  });
});

/**
 * Who may write to whom, on open ground.
 *
 *     Ney (2,2) ── Soult (10,10) ── Girard (3,2)      beside Ney, two links down
 *        │                    └──── Durutte (16,16)   far from everyone
 *        │                    └──── Pajol (5,2)       scouts: sees two hexes
 *        └──── Kellermann (2,16) ── Milhaud (5,4)     two hexes from Pajol
 *
 *     Wellington (2,3), on the other side, beside Ney.
 */
describe('who may be written to', () => {
  const officer = (id: string, unitId: string, superiorId: string | null, faction = 'red') =>
    [id, { id, name: `General ${id}`, faction, unitId, superiorId }] as [string, Commander];
  const at = (id: string, q: number, r: number, faction = 'red', traits: Unit['traits'] = []) => {
    const u = { ...unit(id, faction, [{ q, r }]), traits };
    return [id, u] as [string, Unit];
  };

  const s: CampaignState = {
    ...EMPTY_STATE,
    commanders: new Map([
      officer('ney', 'u-ney', null),
      officer('soult', 'u-soult', 'ney'),
      officer('girard', 'u-girard', 'soult'),
      officer('durutte', 'u-durutte', 'soult'),
      officer('pajol', 'u-pajol', 'soult'),
      officer('kellermann', 'u-kellermann', 'ney'),
      officer('milhaud', 'u-milhaud', 'kellermann'),
      officer('wellington', 'u-wellington', null, 'blue'),
    ]),
    units: new Map([
      at('u-ney', 2, 2),
      at('u-soult', 10, 10),
      at('u-girard', 3, 2),
      at('u-durutte', 16, 16),
      at('u-pajol', 5, 2, 'red', ['scout']),
      at('u-kellermann', 2, 16),
      at('u-milhaud', 5, 4),
      at('u-wellington', 2, 3, 'blue'),
    ]),
  };
  const may = (a: string, b: string) => mayWriteTo(s, world, cfg, a, b);

  it('reaches a direct subordinate and a direct superior, however far away', () => {
    expect(may('ney', 'soult')).toBe(true);
    expect(may('soult', 'ney')).toBe(true);
    expect(may('ney', 'kellermann')).toBe(true);
  });

  it('does not reach two links down when out of sight', () => {
    expect(may('ney', 'durutte')).toBe(false);
    expect(may('durutte', 'ney')).toBe(false);
  });

  it('reaches two links down when the column is in sight', () => {
    expect(may('ney', 'girard')).toBe(true);
    expect(may('girard', 'ney')).toBe(true);
  });

  it('does not reach a peer out of sight: that goes through the common superior', () => {
    expect(may('kellermann', 'soult')).toBe(false);
    expect(may('girard', 'durutte')).toBe(false);
  });

  it('reaches a peer in sight, and sight is one-way', () => {
    // Pajol's scouts see two hexes; Milhaud's line division sees one. Two hexes apart,
    // Pajol may write and Milhaud may not write back until they close up.
    expect(inSight(s, world, cfg, 'pajol', 'milhaud')).toBe(true);
    expect(inSight(s, world, cfg, 'milhaud', 'pajol')).toBe(false);
    expect(may('pajol', 'milhaud')).toBe(true);
    expect(may('milhaud', 'pajol')).toBe(false);
  });

  it('never reaches the enemy, even in plain sight', () => {
    expect(inSight(s, world, cfg, 'ney', 'wellington')).toBe(true);
    expect(may('ney', 'wellington')).toBe(false);
    expect(may('wellington', 'ney')).toBe(false);
  });

  it('never reaches themselves, or somebody who is not there', () => {
    expect(may('ney', 'ney')).toBe(false);
    expect(may('ney', 'nobody')).toBe(false);
    expect(may('nobody', 'ney')).toBe(false);
  });

  it('keeps the chain when a formation is gone, but loses the sight', () => {
    const units = new Map(s.units);
    units.delete('u-girard');
    const bereaved: CampaignState = { ...s, units };
    expect(inSight(bereaved, world, cfg, 'ney', 'girard')).toBe(false);
    expect(mayWriteTo(bereaved, world, cfg, 'ney', 'girard')).toBe(false);
    expect(mayWriteTo(bereaved, world, cfg, 'soult', 'girard')).toBe(true);
  });

  it('lists everyone reachable, in id order', () => {
    expect(addresseesOf(s, world, cfg, 'ney')).toEqual(['girard', 'kellermann', 'soult']);
    expect(addresseesOf(s, world, cfg, 'durutte')).toEqual(['soult']);
    expect(addresseesOf(s, world, cfg, 'nobody')).toEqual([]);
  });
});

describe('riding', () => {
  it('finds a path between two hexes on open ground', () => {
    const path = ridePath(world, cfg, { q: 2, r: 2 }, { q: 8, r: 2 });
    expect(path).not.toBeNull();
    expect(path![0]).toEqual({ q: 2, r: 2 });
    expect(path!.at(-1)).toEqual({ q: 8, r: 2 });
  });

  it('goes the long way when the sender insists on a waypoint', () => {
    const direct = ridePath(world, cfg, { q: 2, r: 2 }, { q: 8, r: 2 })!;
    const around = planRide(world, cfg, { q: 2, r: 2 }, { q: 8, r: 2 }, [{ q: 5, r: 10 }])!;
    // The whole point of `via`: a rider ordered around a wood they think holds pickets
    // takes longer, and takes it willingly.
    expect(around.length).toBeGreaterThan(direct.length);
    expect(around.some((h) => h.q === 5 && h.r === 10)).toBe(true);
  });

  it('returns null when there is nowhere to ride to', () => {
    expect(ridePath(world, cfg, { q: 2, r: 2 }, { q: 99, r: 99 })).toBeNull();
  });
});

describe('formations touching', () => {
  it('counts a column, not a marker', () => {
    // A big division is several kilometres of road. Its tail touches what its head
    // cannot reach, which is exactly why this is measured against `occupied`.
    const long = unit('a', 'red', [
      { q: 5, r: 5 },
      { q: 6, r: 5 },
      { q: 7, r: 5 },
      { q: 8, r: 5 },
    ], 8000);
    const near = unit('b', 'red', [{ q: 9, r: 5 }]);
    const far = unit('c', 'red', [{ q: 15, r: 5 }]);

    expect(formationsTouch(long, near)).toBe(true);
    expect(formationsTouch(long, far)).toBe(false);
  });

  it('is symmetric', () => {
    const a = unit('a', 'red', [{ q: 5, r: 5 }]);
    const b = unit('b', 'red', [{ q: 6, r: 5 }]);
    expect(formationsTouch(a, b)).toBe(formationsTouch(b, a));
  });
});

describe('a rider at a river', () => {
  const from = { q: 2, r: 2 };
  const to = { q: 3, r: 2 };
  /** A minor river along the side between `from` and `to`, with the tags given. */
  const minorRiver = (tags: string[]): World => {
    const side = sideBetween(from, to);
    const riverSides = new Map([
      [sideId(side), { side, catchmentKm2: 10, flow: 0.5, dropM: 0, tags: new Set(tags) }],
    ]);
    return { ...world, riverSides };
  };
  const extra = (w: World) =>
    courierStepHours(w, DEFAULT_CONFIG, from, to) - courierStepHours(world, DEFAULT_CONFIG, from, to);

  it('wades a minor river at a ford’s hour', () => {
    expect(extra(minorRiver([]))).toBeCloseTo(DEFAULT_CONFIG.fordHours);
  });

  // Ported from #90, which pinned these before rivers moved onto hexsides.
  const majorRiver = (tags: string[] = []): World => {
    const side = sideBetween(from, to);
    const riverSides = new Map([
      [sideId(side), { side, catchmentKm2: 1000, flow: 0.5, dropM: 0, tags: new Set(tags) }],
    ]);
    return { ...world, riverSides };
  };

  it('gets over a major river, at a cost, where a division could not', () => {
    expect(extra(majorRiver())).toBeCloseTo(DEFAULT_CONFIG.courierMajorCrossingHours);
  });

  it('crosses free at a bridge', () => {
    expect(extra(majorRiver(['bridge']))).toBeCloseTo(0);
  });

  it('treats a road across the river as a bridge', () => {
    const w = majorRiver();
    const roadEdges = new Map(w.roadEdges);
    roadEdges.set(edgeKey(from, to), { a: from, b: to, tier: 'track', deltaElevationM: 0 });
    expect(extra({ ...w, roadEdges })).toBeLessThan(0.0001);
  });

  it('pays nothing riding along a river rather than across it', () => {
    // A river along the side between `from` and `to`; a ride from `from` to (2, 3) does
    // not cross it.
    const along = { q: 2, r: 3 };
    expect(courierStepHours(majorRiver(), DEFAULT_CONFIG, from, along)).toBeCloseTo(
      courierStepHours(world, DEFAULT_CONFIG, from, along),
    );
  });

  it('fords a major river at a ford’s hour', () => {
    const side = sideBetween(from, to);
    const w = {
      ...world,
      riverSides: new Map([
        [sideId(side), { side, catchmentKm2: 1000, flow: 0.5, dropM: 0, tags: new Set(['ford']) }],
      ]),
    };
    expect(extra(w)).toBeCloseTo(DEFAULT_CONFIG.fordHours);
  });

  it('pays a major river’s price where the minor one runs white', () => {
    for (const tag of ['rapids', 'cataract']) {
      expect(extra(minorRiver([tag])), tag).toBeCloseTo(DEFAULT_CONFIG.courierMajorCrossingHours);
    }
  });
});
