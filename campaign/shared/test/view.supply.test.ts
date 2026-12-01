/**
 * What a client is told about supply: ravaged country and garrisons.
 *
 * Asserted on the serialised payload, as the server's leakage tests are, because what
 * matters is what crosses the wire, not what a typed field happens to hold.
 */

import { readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';

import { DEFAULT_CONFIG } from '../src/config.js';
import { key, type Hex } from '../src/hex.js';
import { commanderVisible } from '../src/recon.js';
import { EMPTY_STATE, type CampaignState } from '../src/state.js';
import type { Unit } from '../src/unit.js';
import { REFEREE_ROLE, commanderRole, viewFor } from '../src/view.js';
import { isWater, parseWorld } from '../src/world.js';

const worldDoc: unknown = JSON.parse(
  readFileSync(new URL('./fixtures/world-32x32.json', import.meta.url), 'utf8'),
);
const world = parseWorld(worldDoc);
const cfg = DEFAULT_CONFIG;
const land = [...world.hexes.values()].filter((h) => !isWater(h)).map((h) => h.coord);
const near = land[0]!;
const far = land.reduce((best, h) =>
  Math.abs(h.q - near.q) + Math.abs(h.r - near.r) > Math.abs(best.q - near.q) + Math.abs(best.r - near.r)
    ? h
    : best,
);

const division = (id: string, faction: string, at: Hex): Unit => ({
  id,
  name: id,
  faction,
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
  traits: [],
  formation: 'rest',
  formationChange: null,
  column: [at],
  hoursMarchedToday: 0,
  corps: null,
  parentUnitId: null,
});

const state: CampaignState = {
  ...EMPTY_STATE,
  factions: new Map([
    ['red', { id: 'red', name: 'Red', color: '#c00' }],
    ['blue', { id: 'blue', name: 'Blue', color: '#00c' }],
  ]),
  units: new Map([
    ['red-1', division('red-1', 'red', near)],
    ['blue-1', division('blue-1', 'blue', far)],
  ]),
  commanders: new Map([
    ['ney', { id: 'ney', name: 'Ney', faction: 'red', unitId: 'red-1', superiorId: null }],
    ['blucher', { id: 'blucher', name: 'Blücher', faction: 'blue', unitId: 'blue-1', superiorId: null }],
  ]),
  // Stripped country where Ney stands, and where the enemy does.
  hexStock: new Map([
    [key(near), 0.25],
    [key(far), 0.4137],
  ]),
  postings: new Map([['blue-1', key(far)]]),
};

const input = { campaignId: 'c', state, worldDoc, world, cfg };

describe('supply in a client’s view', () => {
  it('shows the referee every ravaged hex and every garrison', () => {
    const v = viewFor(input, REFEREE_ROLE);
    expect(v.hexStock).toEqual({ [key(near)]: 0.25, [key(far)]: 0.4137 });
    expect(v.postings).toEqual({ 'blue-1': key(far) });
  });

  it('shows a commander only the stripped country they can see', () => {
    expect(commanderVisible(state, world, cfg, 'ney').has(key(far))).toBe(false);
    const v = viewFor(input, commanderRole('ney'));
    expect(v.hexStock).toEqual({ [key(near)]: 0.25 });
    // Nothing of the enemy's country or garrison reaches the wire, under any field.
    const wire = JSON.stringify({ ...v, world: null });
    expect(wire).not.toContain('0.4137');
    expect(wire).not.toContain('blue-1');
  });

  it('tells a commander about their own posting only', () => {
    const own = { ...input, state: { ...state, postings: new Map([['red-1', key(near)], ['blue-1', key(far)]]) } };
    expect(viewFor(own, commanderRole('ney')).postings).toEqual({ 'red-1': key(near) });
  });
});
