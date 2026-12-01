/**
 * Supply as the console shows it: battle dice, and the date beside the clock.
 */

import { describe, expect, it } from 'vitest';

import { DEFAULT_CONFIG, dateAt } from '@campaign/shared';

import { copy } from '../src/copy.js';
import { normaliseLayers } from '../src/session.js';
import { battleDice } from '../src/supply.js';

const kinds = DEFAULT_CONFIG.supplyKinds;
const carrying = (food: number, equipment: number, disciplines: Record<string, string> = {}) => ({
  paperStrength: 1000,
  supplies: { food: food * 1000, equipment: equipment * 1000 },
  supplyCaps: {},
  disciplines,
});

describe('battle dice', () => {
  it('reads the rules’ table at its corners', () => {
    // Full of both is +2; empty of both is −2; half of both is nothing.
    expect(battleDice(kinds, carrying(7, 20))).toBe(2);
    expect(battleDice(kinds, carrying(0, 0))).toBe(-2);
    expect(battleDice(kinds, carrying(3.5, 10))).toBe(0);
  });

  it('adds what the level is worth: half rations cost a die, free fire gains one', () => {
    expect(battleDice(kinds, carrying(3.5, 10, { food: 'half' }))).toBe(-1);
    expect(battleDice(kinds, carrying(3.5, 10, { equipment: 'free' }))).toBe(1);
  });

  it('says so in words', () => {
    expect(copy.supply.diceValue(0)).toBe('no effect');
    expect(copy.supply.diceValue(1)).toBe('+1 die');
    expect(copy.supply.diceValue(-2)).toBe('−2 dice');
  });
});

describe('the date', () => {
  it('names the day the campaign clock is on', () => {
    const d = dateAt({ startDate: '1815-06-15' }, 3 * 24 + 10);
    expect(copy.clock.date(d.day, d.month, d.year)).toBe('18 June 1815');
  });
});

describe('the foraged-country layer', () => {
  it('is on for a browser that saved its layers before the layer existed', () => {
    expect(normaliseLayers({ ground: 'terrain', names: true }).foraged).toBe(true);
  });
});
