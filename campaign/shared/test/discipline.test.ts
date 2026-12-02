/**
 * Ration and ammunition orders: who they reach, and what the levels cost.
 */

import { readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';

import type { Commander } from '../src/commander.js';
import { DEFAULT_CONFIG } from '../src/config.js';
import { cascadeOf, combatUse, rationMarchFatigue, restRecovery } from '../src/discipline.js';
import { apply, type Command } from '../src/engine.js';
import { campDay } from '../src/fatigue.js';
import type { Hex } from '../src/hex.js';
import { EMPTY_STATE, type CampaignState } from '../src/state.js';
import type { Unit } from '../src/unit.js';
import { parseWorld } from '../src/world.js';

const cfg = DEFAULT_CONFIG;
const kinds = cfg.supplyKinds;
const world = parseWorld(
  JSON.parse(readFileSync(new URL('./fixtures/world-32x32.json', import.meta.url), 'utf8')),
);

function division(id: string, at: Hex, opts: Partial<Unit> = {}): Unit {
  return {
    id,
    name: id,
    faction: 'red',
    kind: 'infantry',
    paperStrength: 10000,
    fatigue: 40,
    experience: 0,
    morale: 20,
    supplies: { food: 70000, equipment: 200000 },
    supplyCaps: {},
    disciplines: {},
    guns: 0,
    marchSpeedKmh: 3,
    spacingM: 0.5,
    spacingMultiplier: 1,
    traits: [],
    formation: 'rest',
    formationChange: null,
    column: [at],
    hoursMarchedToday: 0,
    corps: null,
    parentUnitId: null,
    ...opts,
  };
}

/**
 * Units, and a commander riding with each, answering to whoever rides with the formation
 * named in `chain` — the chain of command, written as formation to formation.
 */
const stateOf = (units: Unit[], chain: Readonly<Record<string, string>> = {}): CampaignState => ({
  ...EMPTY_STATE,
  clockHours: 6,
  nextSeq: 1,
  units: new Map(units.map((u) => [u.id, u])),
  commanders: new Map(
    units
      .filter((u) => u.parentUnitId === null)
      .map((u): [string, Commander] => [
        `c-${u.id}`,
        {
          id: `c-${u.id}`,
          name: u.id,
          faction: u.faction,
          unitId: u.id,
          superiorId: chain[u.id] === undefined ? null : `c-${chain[u.id]}`,
        },
      ]),
  ),
});

describe('who a ration order reaches', () => {
  // A corps headquarters with two divisions beside it, a third detached down the road with
  // a brigade of its own beside it, and another corps's division touching the headquarters.
  const hq = division('hq', { q: 10, r: 10 }, { kind: 'hq' });
  const near = division('near', { q: 11, r: 10 });
  const nearer = division('nearer', { q: 12, r: 10 });
  const far = division('far', { q: 20, r: 10 });
  const farBrigade = division('far-brigade', { q: 21, r: 10 });
  const peer = division('peer', { q: 10, r: 11 });
  const patrol = division('patrol', { q: 10, r: 10 }, { paperStrength: 20, parentUnitId: 'hq' });
  const s = stateOf([hq, near, nearer, far, farBrigade, peer, patrol], {
    near: 'hq',
    nearer: 'near',
    far: 'hq',
    'far-brigade': 'far',
  });

  it('reaches the formation and every subordinate touching it, and theirs in turn', () => {
    expect(cascadeOf(s, cfg, 'hq')).toEqual(['hq', 'near', 'nearer']);
  });

  it('stops at a detached subordinate and everything under it', () => {
    const reached = cascadeOf(s, cfg, 'hq');
    expect(reached).not.toContain('far');
    expect(reached).not.toContain('far-brigade');
    // Given to the detached division itself, by despatch, it reaches its own brigade.
    expect(cascadeOf(s, cfg, 'far')).toEqual(['far', 'far-brigade']);
  });

  it('never reaches a peer, however close, nor a patrol', () => {
    expect(cascadeOf(s, cfg, 'hq')).not.toContain('peer');
    expect(cascadeOf(s, cfg, 'hq')).not.toContain('patrol');
  });
});

describe('setting a level', () => {
  const hq = division('hq', { q: 10, r: 10 }, { kind: 'hq' });
  const near = division('near', { q: 11, r: 10 });
  const run = (cmd: Command, state = stateOf([hq, near], { near: 'hq' }), force = false) =>
    apply(cmd, state, world, 'strict', { cfg, force });

  it('puts the formation and those attached to it on the level', () => {
    const out = run({ kind: 'set_discipline', unitId: 'hq', supply: 'food', level: 'half' });
    expect(out.ok).toBe(true);
    expect(out.state.units.get('hq')!.disciplines).toEqual({ food: 'half' });
    expect(out.state.units.get('near')!.disciplines).toEqual({ food: 'half' });
  });

  it('reaches only the one formation when told not to pass it on', () => {
    const out = run({ kind: 'set_discipline', unitId: 'hq', supply: 'food', level: 'half', cascade: false });
    expect(out.state.units.get('near')!.disciplines).toEqual({});
  });

  it('writes nothing down for the usual level, so a retuned default reaches it', () => {
    const halved = run({ kind: 'set_discipline', unitId: 'hq', supply: 'food', level: 'half' }).state;
    const back = run({ kind: 'set_discipline', unitId: 'hq', supply: 'food', level: 'full' }, halved);
    expect(back.state.units.get('hq')!.disciplines).toEqual({});
  });

  it('refuses a kind or a level the campaign does not have', () => {
    expect(run({ kind: 'set_discipline', unitId: 'hq', supply: 'mana', level: 'half' }).ok).toBe(false);
    expect(run({ kind: 'set_discipline', unitId: 'hq', supply: 'food', level: 'feast' }).ok).toBe(false);
  });

  it('puts nobody on starving rations by order, unless the referee insists', () => {
    const cmd: Command = { kind: 'set_discipline', unitId: 'hq', supply: 'food', level: 'starving' };
    expect(run(cmd).ok).toBe(false);
    expect(run(cmd, undefined, true).state.units.get('hq')!.disciplines).toEqual({
      food: 'starving',
    });
  });
});

describe('fighting, by hand', () => {
  const run = (u: Unit, hours: number) =>
    apply({ kind: 'record_combat', unitId: u.id, hours }, stateOf([u]), world, 'strict', { cfg });

  it('uses an hour of equipment a man an hour, and adds the rules’ fatigue', () => {
    const u = division('d', { q: 10, r: 10 });
    const after = run(u, 3).state.units.get('d')!;
    expect(after.supplies.equipment).toBe(200000 - 3 * 10000);
    expect(after.fatigue).toBe(u.fatigue + 3 * cfg.combatFatiguePerHour);
    // Food is eaten by the day, not the fight.
    expect(after.supplies.food).toBe(70000);
  });

  it('uses less on strict ammunition and more when firing freely', () => {
    const strict = combatUse(kinds, division('d', { q: 1, r: 1 }, { disciplines: { equipment: 'strict' } }), 1);
    const free = combatUse(kinds, division('d', { q: 1, r: 1 }, { disciplines: { equipment: 'free' } }), 1);
    expect(strict.equipment).toBeCloseTo(7000);
    expect(free.equipment).toBeCloseTo(15000);
  });

  it('runs dry and no further', () => {
    const u = division('d', { q: 10, r: 10 }, { supplies: { food: 70000, equipment: 5000 } });
    expect(run(u, 4).state.units.get('d')!.supplies.equipment).toBe(0);
  });

  it('refuses a fight of no length, or longer than a day', () => {
    const u = division('d', { q: 10, r: 10 });
    for (const h of [0, -1, 25, Number.NaN]) expect(run(u, h).ok, String(h)).toBe(false);
  });
});

describe('what rations do to marching and resting', () => {
  const on = (level: string) => division('d', { q: 1, r: 1 }, { disciplines: { food: level } });

  it('tires hungry men faster on the road, and fed men no faster', () => {
    expect(rationMarchFatigue(kinds, on('full'), 10)).toBe(0);
    expect(rationMarchFatigue(kinds, on('generous'), 10)).toBe(0);
    expect(rationMarchFatigue(kinds, on('half'), 10)).toBe(5);
    expect(rationMarchFatigue(kinds, on('quarter'), 10)).toBe(10);
  });

  it('gives no rest back below full rations, and a little more on generous', () => {
    expect(restRecovery(kinds, on('half'))).toBe(0);
    expect(restRecovery(kinds, on('quarter'))).toBe(0);
    expect(campDay(cfg, on('half')).fatigue).toBe(0);
    expect(campDay(cfg, on('full')).fatigue).toBe(cfg.campFatigueRecoveryPerDay);
    expect(campDay(cfg, on('generous')).fatigue).toBe(cfg.campFatigueRecoveryPerDay * 1.25);
  });

  it('still lets a camp on half rations recover its morale', () => {
    // Only fatigue is held back; the rules' morale for a day's rest is unchanged.
    expect(campDay(cfg, on('half')).morale).toBeGreaterThan(0);
  });
});
