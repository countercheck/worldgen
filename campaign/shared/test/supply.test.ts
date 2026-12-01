/**
 * Kinds of supply, and the arithmetic they share.
 *
 * The load-bearing test is the first: that scoring each kind on its own and adding
 * reproduces Vol de l'Aigle's food-against-ammunition table cell for cell. If it ever
 * stops doing so, either the bands or the rounding have drifted from the rules.
 */

import { describe, expect, it } from 'vitest';

import { DEFAULT_CONFIG } from '../src/config.js';
import {
  bandDice,
  DEFAULT_SUPPLY_KINDS,
  disciplineOf,
  EQUIPMENT,
  fillFraction,
  FOOD,
  measureOf,
  remaining,
  supplyDice,
  VDA_FILL_BANDS,
} from '../src/supply.js';

/** Booklet 1, combat efficacy: rows are food 0–20 … 81–100%, columns ammunition. */
const VDA_TABLE = [
  [-2, -2, -1, -1, 0],
  [-2, -1, -1, 0, 1],
  [-1, -1, 0, 1, 1],
  [-1, 0, 1, 1, 2],
  [0, 1, 1, 2, 2],
];

/** A fullness inside each of the rules' five bands. */
const BAND_MIDDLES = [0.1, 0.3, 0.5, 0.7, 0.9];

describe('battle dice', () => {
  it("reproduces every cell of Vol de l'Aigle's table", () => {
    for (let f = 0; f < 5; f++) {
      for (let a = 0; a < 5; a++) {
        const dice = supplyDice(DEFAULT_SUPPLY_KINDS, {
          food: BAND_MIDDLES[f]!,
          equipment: BAND_MIDDLES[a]!,
        });
        expect(dice, `food band ${f}, ammunition band ${a}`).toBe(VDA_TABLE[f]![a]);
      }
    }
  });

  it('reads the band edges as the rules print them', () => {
    // 0–20, 21–40: twenty percent is still the bottom band, and anything over it is not.
    expect(bandDice(VDA_FILL_BANDS, 0)).toBe(-1);
    expect(bandDice(VDA_FILL_BANDS, 0.2)).toBe(-1);
    expect(bandDice(VDA_FILL_BANDS, 0.21)).toBe(-0.5);
    expect(bandDice(VDA_FILL_BANDS, 1)).toBe(1);
  });

  it('never answers with a negative zero', () => {
    // A small negative score rounds to -0, which prints as 0 and fails an equality check.
    const grumbling = { ...FOOD, id: 'tobacco', fillBands: [{ upToPercent: 100, dice: -0.25 }] };
    const dice = supplyDice({ tobacco: grumbling }, { tobacco: 0.5 });
    expect(Object.is(dice, 0)).toBe(true);
  });

  it('lets a third kind add its own score', () => {
    const water = { ...FOOD, id: 'water' };
    const kinds = { ...DEFAULT_SUPPLY_KINDS, water };
    // Full on everything: +1 three times.
    expect(supplyDice(kinds, { food: 1, equipment: 1, water: 1 })).toBe(3);
  });

  it('ignores a kind the campaign does not register', () => {
    expect(supplyDice(DEFAULT_SUPPLY_KINDS, { food: 1, equipment: 1, mana: 0 })).toBe(2);
  });
});

describe('fullness', () => {
  it('is the pool against what the soldiers could carry', () => {
    expect(fillFraction(3500, 7, 1000)).toBe(0.5);
  });

  it('is clamped, since a referee may load a division past its wagons', () => {
    expect(fillFraction(10_000, 7, 1000)).toBe(1);
    expect(fillFraction(-5, 7, 1000)).toBe(0);
  });

  it('is zero for a formation with nobody in it', () => {
    expect(fillFraction(100, 7, 0)).toBe(0);
  });
});

describe('how long a pool lasts', () => {
  const MEN = 1000;
  const WEEK = 7 * MEN;

  it('is counted in days for food and hours for equipment', () => {
    expect(measureOf(FOOD)).toBe('days');
    expect(measureOf(EQUIPMENT)).toBe('hours');
  });

  it('stretches with short rations and shrinks with generous ones', () => {
    expect(remaining(FOOD, WEEK, MEN, 'full')).toBe(7);
    expect(remaining(FOOD, WEEK, MEN, 'half')).toBe(14);
    expect(remaining(FOOD, WEEK, MEN, 'quarter')).toBe(28);
    expect(remaining(FOOD, WEEK, MEN, 'generous')).toBeCloseTo(4.67, 2);
  });

  it('goes up when men are lost, because their bread stays in the wagons', () => {
    expect(remaining(FOOD, WEEK, MEN * 0.5, 'full')).toBe(14);
  });

  it('is zero when the pool is empty, whatever the level', () => {
    expect(remaining(FOOD, 0, MEN, 'starving')).toBe(0);
    expect(remaining(FOOD, 0, MEN, 'full')).toBe(0);
  });

  it('is endless when nothing is being used and something is left', () => {
    expect(remaining(FOOD, 10, MEN, 'starving')).toBe(Infinity);
  });

  it('follows ammunition discipline for equipment', () => {
    const pool = 20 * MEN;
    expect(remaining(EQUIPMENT, pool, MEN, 'normal')).toBe(20);
    expect(remaining(EQUIPMENT, pool, MEN, 'free')).toBeCloseTo(13.33, 2);
    expect(remaining(EQUIPMENT, pool, MEN, 'strict')).toBeCloseTo(28.57, 2);
  });
});

describe('ration levels', () => {
  it('falls back to the default for a level the kind no longer has', () => {
    // A unit's level is in the log for good; a ruleset that drops one must not strand it.
    expect(disciplineOf(FOOD, 'feast')).toBe(FOOD.disciplines.full);
    expect(disciplineOf(FOOD, undefined)).toBe(FOOD.disciplines.full);
  });

  it('lets nobody recover from fatigue below full rations', () => {
    for (const level of ['starving', 'quarter', 'half']) {
      expect(disciplineOf(FOOD, level).fatigueRecovery, level).toBe(0);
    }
    expect(disciplineOf(FOOD, 'full').fatigueRecovery).toBe(1);
    expect(disciplineOf(FOOD, 'generous').fatigueRecovery).toBeGreaterThan(1);
  });

  it('has starving disengage, and surrender only when broken', () => {
    expect(FOOD.disciplines.starving!.onContact).toBe('disengage_or_surrender_if_broken');
    expect(FOOD.disciplines.half!.onContact).toBeNull();
  });

  it('keeps starving out of a commander’s hands', () => {
    for (const [id, kind] of Object.entries(DEFAULT_SUPPLY_KINDS)) {
      for (const [level, d] of Object.entries(kind.disciplines)) {
        expect(d.forcedOnly, `${id}.${level}`).toBe(level === 'starving');
      }
    }
  });
});

describe('the registered kinds', () => {
  it('are the campaign default', () => {
    expect(DEFAULT_CONFIG.supplyKinds).toBe(DEFAULT_SUPPLY_KINDS);
    expect(Object.keys(DEFAULT_CONFIG.supplyKinds).sort()).toEqual(['equipment', 'food']);
  });

  it('are each well-formed', () => {
    for (const [id, kind] of Object.entries(DEFAULT_SUPPLY_KINDS)) {
      expect(kind.id, id).toBe(id);
      expect(Object.hasOwn(kind.disciplines, kind.defaultDiscipline), id).toBe(true);
      expect(kind.disciplines[kind.defaultDiscipline]!.forcedOnly, id).toBe(false);
      expect(measureOf(kind), id).not.toBeNull();
      expect(kind.defaultCap, id).toBeGreaterThan(0);

      const edges = kind.fillBands.map((b) => b.upToPercent);
      expect(edges, id).toEqual([...edges].sort((x, y) => x - y));
      expect(edges.at(-1), id).toBe(100);

      if (kind.onEmpty.kind === 'force_discipline') {
        // The level it forces has to exist, and has to be one nobody can order.
        expect(kind.disciplines[kind.onEmpty.level]?.forcedOnly, id).toBe(true);
      }
    }
  });
});
