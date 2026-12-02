/**
 * The calendar, and what the country can feed.
 *
 * The yield is read from a real generated world rather than a fixture shaped to agree, so
 * a change in what the generator writes — or what its numbers mean — shows here.
 */

import { readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';

import { dateAt, isCampaignDate, recoveryPerDay } from '../src/calendar.js';
import { DEFAULT_CONFIG } from '../src/config.js';
import { hexStock, hexYield, stockState } from '../src/hexstock.js';
import { EMPTY_STATE, reduce, type CampaignState } from '../src/state.js';
import type { EventPayload } from '../src/events.js';
import { isWater, parseWorld, projectWorld } from '../src/world.js';

const doc: unknown = JSON.parse(
  readFileSync(new URL('./fixtures/world-32x32.json', import.meta.url), 'utf8'),
);
const world = parseWorld(doc);
const cfg = DEFAULT_CONFIG;

const apply = (s: CampaignState, payload: EventPayload): CampaignState =>
  reduce(s, {
    seq: s.nextSeq,
    clockHours: s.clockHours,
    actor: { kind: 'referee' },
    payload,
    forced: false,
    strictness: 'strict',
    bypassed: [],
  });

describe('the calendar', () => {
  const june = { startDate: '1815-06-01' };

  it('starts at midnight on the start date', () => {
    expect(dateAt(june, 0)).toEqual({ year: 1815, month: 6, day: 1 });
    expect(dateAt(june, 23)).toEqual({ year: 1815, month: 6, day: 1 });
    expect(dateAt(june, 24)).toEqual({ year: 1815, month: 6, day: 2 });
  });

  it('turns the month and the year as a calendar does', () => {
    expect(dateAt(june, 30 * 24)).toEqual({ year: 1815, month: 7, day: 1 });
    expect(dateAt({ startDate: '1815-12-31' }, 24)).toEqual({ year: 1816, month: 1, day: 1 });
    // 1816 is a leap year: the twenty-ninth comes before March.
    expect(dateAt({ startDate: '1816-02-28' }, 24)).toEqual({ year: 1816, month: 2, day: 29 });
  });

  it('refuses a date that is not on the calendar', () => {
    expect(isCampaignDate('1815-06-18')).toBe(true);
    for (const bad of ['1815-02-30', '1815-13-01', '18 June 1815', '']) {
      expect(isCampaignDate(bad), bad).toBe(false);
    }
  });

  it('gives ravaged country something back in good months and nothing in lean ones', () => {
    const at = (startDate: string) => recoveryPerDay({ ...cfg, startDate }, 0);
    expect(at('1815-06-15')).toBeCloseTo(0.2 / 30);
    expect(at('1815-12-15')).toBe(0);
    // Every month the table names, in the order it names them.
    cfg.recoveryPerMonth.forEach((rate, i) => {
      const iso = `1815-${String(i + 1).padStart(2, '0')}-01`;
      expect(at(iso), iso).toBeCloseTo(rate / 30);
    });
  });

  it('has a default start date the calendar accepts and a rate for every month', () => {
    expect(isCampaignDate(cfg.startDate)).toBe(true);
    expect(cfg.recoveryPerMonth).toHaveLength(12);
    for (const r of cfg.recoveryPerMonth) expect(r).toBeGreaterThanOrEqual(0);
  });
});

describe("a generated world's food", () => {
  const land = [...world.hexes.values()].filter((h) => !isWater(h));
  const towns = new Set(world.settlements.map((t) => `${t.coord.q},${t.coord.r}`));
  const inTown = (h: (typeof land)[number]) => towns.has(`${h.coord.q},${h.coord.r}`);
  const farmed = land.filter((h) => h.ruralPopulation > 0 && !inTown(h));

  it('reads the people working each hex', () => {
    expect(farmed.length).toBeGreaterThan(0);
    for (const h of world.hexes.values()) expect(h.ruralPopulation).toBeGreaterThanOrEqual(0);
  });

  it('reads the share of the harvest that leaves the farm from the world, not a default', () => {
    expect(world.config.marketableSurplusFraction).toBeGreaterThan(0);
    expect(world.config.marketableSurplusFraction).toBeLessThan(1);
  });

  it('sends the people working each hex to a client, which needs them to draw the country', () => {
    const projected = parseWorld(projectWorld(doc));
    for (const [k, h] of world.hexes) {
      expect(projected.hexes.get(k)!.ruralPopulation).toBeCloseTo(h.ruralPopulation, 2);
    }
  });

  it('splits each hex into surplus and reserve in the proportion the generator grew them', () => {
    const s = world.config.marketableSurplusFraction;
    for (const h of farmed) {
      const y = hexYield(world, cfg, h);
      expect(y.reserve).toBeCloseTo(h.ruralPopulation * cfg.forageYieldMultiplier);
      expect(y.surplus / y.reserve).toBeCloseTo(s / (1 - s));
    }
  });

  it('feeds nobody from water or from country nobody farms', () => {
    for (const h of world.hexes.values()) {
      if (h.ruralPopulation > 0 || inTown(h)) continue;
      expect(hexYield(world, cfg, h)).toEqual({ surplus: 0, reserve: 0 });
    }
  });

  it('scales both tiers with the forage multiplier', () => {
    const h = farmed[0]!;
    const once = hexYield(world, { ...cfg, forageYieldMultiplier: 1 }, h);
    const thrice = hexYield(world, { ...cfg, forageYieldMultiplier: 3 }, h);
    expect(thrice.surplus).toBeCloseTo(3 * once.surplus);
    expect(thrice.reserve).toBeCloseTo(3 * once.reserve);
  });

  it("adds a town's people to its reserve only, by the town share", () => {
    expect(world.settlements.length).toBeGreaterThan(0);
    for (const t of world.settlements) {
      const h = world.hexes.get(`${t.coord.q},${t.coord.r}`)!;
      const none = hexYield(world, { ...cfg, townForageShare: 0 }, h);
      const some = hexYield(world, cfg, h);
      expect(some.surplus).toBeCloseTo(none.surplus);
      expect(some.reserve - none.reserve).toBeCloseTo(
        t.population * cfg.townForageShare * cfg.forageYieldMultiplier,
      );
    }
  });

  it('is whole until somebody forages it, and has nothing off the map', () => {
    const k = `${farmed[0]!.coord.q},${farmed[0]!.coord.r}`;
    expect(hexStock(world, cfg, EMPTY_STATE, k).state).toBe(1);
    expect(hexStock(world, cfg, EMPTY_STATE, '999,999')).toMatchObject({ surplus: 0, reserve: 0 });
  });
});

describe('recovery in the log', () => {
  const ravaged: CampaignState = { ...EMPTY_STATE, hexStock: new Map([['3,4', 0.5], ['5,5', 0.9]]) };

  it('writes down what each hex has back', () => {
    const after = apply(ravaged, { kind: 'hexes_recovered', hexes: [{ hex: '3,4', state: 0.6 }] });
    expect(stockState(after, '3,4')).toBe(0.6);
    expect(stockState(after, '5,5')).toBe(0.9);
  });

  it('forgets a hex once it is whole again', () => {
    const after = apply(ravaged, { kind: 'hexes_recovered', hexes: [{ hex: '5,5', state: 1 }] });
    expect(after.hexStock.has('5,5')).toBe(false);
    expect(stockState(after, '5,5')).toBe(1);
  });
});
