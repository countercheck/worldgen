/**
 * Kinds of supply, and the arithmetic every kind shares.
 *
 * The engine knows nothing about bread. A campaign's config registers the kinds of supply
 * it uses, and each kind carries its own rules: what uses it up, what it is rationed at,
 * what it is worth in a battle, and what happens when it runs out. The Napoleonic game
 * registers food and equipment; fuel, water or mana would be more entries in the same map.
 *
 * Pools are absolute — soldier-days of food, soldier-hours of combat — rather than Vol de
 * l'Aigle's percentage of an unstated whole. A percentage is not conserved: a division
 * that loses a third of its men keeps the same wagons, and its bread should last longer.
 * The percentage survives only where the rules read it, the battle dice, and there it is
 * worked out from the pool when asked for.
 *
 * Pure: no state, no I/O. What a midnight does with these numbers lives with the clock.
 */

/** What contact with an attacking enemy does to a unit at this level. */
export type ContactRule = 'disengage_or_surrender_if_broken';

/**
 * A level a kind of supply can be used at: half rations, strict ammunition.
 *
 * Every effect is a number here so a ruleset can bend it. `combatDice` is recorded and
 * shown before combat exists, and read once it does.
 */
export interface Discipline {
  /** Multiplier on what the kind uses up. Half rations is 0.5. */
  readonly consumption: number;
  readonly combatDice: number;
  /** Added to the fatigue table for every hour on the road. */
  readonly fatiguePerMarchHour: number;
  /** Fatigue a day whatever the unit does: men falling out, not men marching. */
  readonly fatiguePerDay: number;
  /**
   * Multiplier on the fatigue a resting unit sheds. Zero below full rations: hungry men do
   * not get their strength back however long they sit.
   */
  readonly fatigueRecovery: number;
  readonly moralePerDay: number;
  /** Null: contact does nothing special. */
  readonly onContact: ContactRule | null;
  /** Only the engine and the referee may set it. No commander orders their men to starve. */
  readonly forcedOnly: boolean;
}

/** A band of fullness and what it is worth in a battle, read upward to `upToPercent`. */
export interface FillBand {
  readonly upToPercent: number;
  readonly dice: number;
}

/** What happens when a kind's pool is empty. */
export type EmptyRule =
  /** Every contact with the enemy is a disengagement. */
  | { readonly kind: 'cannot_fight' }
  /** The unit is put on this level until the pool has something in it again. */
  | { readonly kind: 'force_discipline'; readonly level: string };

/** Per soldier, per whatever uses it. A kind gives whichever apply. */
export interface Consumption {
  readonly perDay?: number;
  readonly perCombatHour?: number;
  readonly perKmMarched?: number;
}

/** What a pool's remaining amount is counted in, for a commander's screen. */
export type Measure = 'days' | 'hours' | 'km';

export interface SupplyKind {
  readonly id: string;
  readonly consumption: Consumption;
  /** Per soldier, when the order of battle does not give a formation its own. */
  readonly defaultCap: number;
  /** Which of a hex's stocks this kind forages from. Null: it is not found on the land. */
  readonly forage: { readonly from: string } | null;
  /** In the order a form offers them, scarcest first. */
  readonly disciplines: Readonly<Record<string, Discipline>>;
  readonly defaultDiscipline: string;
  /** Lowest band first; the last reaches 100. */
  readonly fillBands: readonly FillBand[];
  readonly onEmpty: EmptyRule;
  /**
   * Below this much, in the kind's measure at the formation's level, the referee hears of
   * it: the first midnight it falls under. Absent: never.
   */
  readonly lowAt?: number;
}

export type SupplyKinds = Readonly<Record<string, SupplyKind>>;

const NEUTRAL: Discipline = {
  consumption: 1,
  combatDice: 0,
  fatiguePerMarchHour: 0,
  fatiguePerDay: 0,
  fatigueRecovery: 1,
  moralePerDay: 0,
  onContact: null,
  forcedOnly: false,
};

/**
 * Vol de l'Aigle's combat efficacy, one kind at a time.
 *
 * The rules print a 5 × 5 table of food against ammunition, which looks like an
 * interaction and is not: give each kind −1, −½, 0, +½, +1 by fullness, add, and round away
 * from zero, and every one of the 25 cells comes out as printed. So a third kind adds its
 * own score and nothing is lost.
 */
export const VDA_FILL_BANDS: readonly FillBand[] = [
  { upToPercent: 20, dice: -1 },
  { upToPercent: 40, dice: -0.5 },
  { upToPercent: 60, dice: 0 },
  { upToPercent: 80, dice: 0.5 },
  { upToPercent: 100, dice: 1 },
];

/**
 * Food, in soldier-days.
 *
 * Seven days to a man is a judgement: the period's four to six days in the pack, plus the
 * wagons. Starving follows the rules (§VI-6): a starving unit attacked with morale left
 * disengages, and surrenders only once broken. The fatigue and morale costs of short
 * rations are judgements, to be tuned in play.
 */
export const FOOD: SupplyKind = {
  id: 'food',
  consumption: { perDay: 1 },
  defaultCap: 7,
  forage: { from: 'food' },
  disciplines: {
    starving: {
      consumption: 0,
      combatDice: -3,
      fatiguePerMarchHour: 2,
      fatiguePerDay: 5,
      fatigueRecovery: 0,
      moralePerDay: -5,
      onContact: 'disengage_or_surrender_if_broken',
      forcedOnly: true,
    },
    quarter: {
      ...NEUTRAL,
      consumption: 0.25,
      combatDice: -2,
      fatiguePerMarchHour: 1,
      fatigueRecovery: 0,
      moralePerDay: -3,
    },
    half: {
      ...NEUTRAL,
      consumption: 0.5,
      combatDice: -1,
      fatiguePerMarchHour: 0.5,
      fatigueRecovery: 0,
      moralePerDay: -1,
    },
    full: NEUTRAL,
    generous: { ...NEUTRAL, consumption: 1.5, fatigueRecovery: 1.25, moralePerDay: 2 },
  },
  defaultDiscipline: 'full',
  fillBands: VDA_FILL_BANDS,
  onEmpty: { kind: 'force_discipline', level: 'starving' },
  // Two days is a judgement: time for a despatch to reach somebody who can send bread.
  lowAt: 2,
};

/**
 * Equipment — ammunition and everything else an army wears out — in soldier-hours of combat.
 *
 * Twenty hours to a man is the rules' 5% an hour (§VI-5). At zero a unit cannot fight.
 */
export const EQUIPMENT: SupplyKind = {
  id: 'equipment',
  consumption: { perCombatHour: 1 },
  defaultCap: 20,
  forage: null,
  disciplines: {
    strict: { ...NEUTRAL, consumption: 0.7, combatDice: -1 },
    normal: NEUTRAL,
    free: { ...NEUTRAL, consumption: 1.5, combatDice: 1 },
  },
  defaultDiscipline: 'normal',
  fillBands: VDA_FILL_BANDS,
  onEmpty: { kind: 'cannot_fight' },
  // A judgement: a quarter of the usual load, about one more day's hard fighting.
  lowAt: 5,
};

export const DEFAULT_SUPPLY_KINDS: SupplyKinds = { food: FOOD, equipment: EQUIPMENT };

/**
 * A kind's level by name, or its default when the name is not one it has.
 *
 * Falling back rather than throwing because a unit's level is in the log for good, and a
 * ruleset may since have dropped it. A campaign that cannot open is worse than a division
 * read at full rations.
 */
export function disciplineOf(kind: SupplyKind, level: string | undefined): Discipline {
  const found = level !== undefined && Object.hasOwn(kind.disciplines, level);
  return found ? kind.disciplines[level]! : kind.disciplines[kind.defaultDiscipline]!;
}

/** What the pool is counted in: the first of its consumption bases it has. */
export function measureOf(kind: SupplyKind): Measure | null {
  if (kind.consumption.perDay !== undefined) return 'days';
  if (kind.consumption.perCombatHour !== undefined) return 'hours';
  if (kind.consumption.perKmMarched !== undefined) return 'km';
  return null;
}

function ratePerMouth(kind: SupplyKind): number {
  const c = kind.consumption;
  return c.perDay ?? c.perCombatHour ?? c.perKmMarched ?? 0;
}

/**
 * How long a pool lasts at a level, in the kind's own measure.
 *
 * At the level the unit is on, so half rations visibly doubles the days. Infinite when
 * nothing is being used up and something is left; zero when nothing is left.
 */
export function remaining(kind: SupplyKind, pool: number, mouths: number, level?: string): number {
  if (pool <= 0) return 0;
  const use = mouths * ratePerMouth(kind) * disciplineOf(kind, level).consumption;
  return use > 0 ? pool / use : Infinity;
}

/**
 * How full a pool is, 0..1, against what this many soldiers could carry.
 *
 * Zero for a formation with nobody in it: it has nothing to fight with either way.
 */
export function fillFraction(pool: number, capPerMouth: number, mouths: number): number {
  const most = capPerMouth * mouths;
  if (most <= 0) return 0;
  return Math.min(1, Math.max(0, pool / most));
}

/** One kind's battle score at this fullness. */
export function bandDice(bands: readonly FillBand[], fill: number): number {
  const percent = fill * 100;
  for (const band of bands) if (percent <= band.upToPercent) return band.dice;
  return bands.at(-1)?.dice ?? 0;
}

/**
 * The dice a unit's supplies are worth at the start of a battle.
 *
 * Each kind's score, added, rounded away from zero. Read once, when the battle starts, and
 * held for its length, as the rules do.
 */
export function supplyDice(
  kinds: SupplyKinds,
  fills: Readonly<Record<string, number>>,
): number {
  let total = 0;
  for (const [id, fill] of Object.entries(fills)) {
    const kind = kinds[id];
    if (kind !== undefined) total += bandDice(kind.fillBands, fill);
  }
  const rounded = Math.sign(total) * Math.round(Math.abs(total));
  // Math.sign(-0.25) * 0 is -0, which prints as 0 and compares unequal to it.
  return rounded === 0 ? 0 : rounded;
}

// ---- a formation's supplies ----------------------------------------------

/**
 * What a formation carries, kind by kind.
 *
 * Sparse where it can be: a cap or a level that is the kind's own default is not written
 * down, so a campaign that retunes a default retunes every formation that never had its
 * own. Pools are always written, because an empty pool and an unknown one are not the same.
 */
export interface Supplied {
  readonly paperStrength: number;
  /** By kind id, in each kind's own absolute measure: soldier-days of food. */
  readonly supplies: Readonly<Record<string, number>>;
  /** Per soldier, by kind id, where this formation differs from the kind's default. */
  readonly supplyCaps: Readonly<Record<string, number>>;
  /** Ration and ammunition levels, by kind id, where not the kind's default. */
  readonly disciplines: Readonly<Record<string, string>>;
}

/** What one soldier of this formation can carry of a kind. */
export const capOf = (kind: SupplyKind, caps: Readonly<Record<string, number>>): number =>
  caps[kind.id] ?? kind.defaultCap;

/** The pool that lasts `amount` of the kind's measure at its default level. */
export const poolFor = (kind: SupplyKind, amount: number, mouths: number): number =>
  Math.max(0, amount) * mouths * ratePerMouth(kind);

/** Every registered kind, full to what this many soldiers carry. */
export function fullSupplies(
  kinds: SupplyKinds,
  mouths: number,
  caps: Readonly<Record<string, number>> = {},
): Record<string, number> {
  return Object.fromEntries(
    Object.values(kinds).map((k) => [k.id, poolFor(k, capOf(k, caps), mouths)]),
  );
}

/** One kind as a commander's screen shows it. */
export interface SupplyStatus {
  readonly kind: SupplyKind;
  readonly pool: number;
  /** Per soldier, in the kind's measure. */
  readonly cap: number;
  /** The level the formation is on, by name. */
  readonly level: string;
  /** How long the pool lasts at that level, in the kind's measure. */
  readonly remaining: number;
  /** How long it would last at the kind's default level: what the referee edits. */
  readonly atDefault: number;
  /** 0..1, what the battle dice read. */
  readonly fill: number;
}

/**
 * Every registered kind's standing for a formation, in the order the kinds are registered.
 *
 * Mouths are paper strength: the missing and the ill are off the rolls and off the bread.
 */
export function supplyStatuses(kinds: SupplyKinds, s: Supplied): SupplyStatus[] {
  return Object.values(kinds).map((kind) => {
    const pool = s.supplies[kind.id] ?? 0;
    const cap = capOf(kind, s.supplyCaps);
    const level = Object.hasOwn(kind.disciplines, s.disciplines[kind.id] ?? '')
      ? s.disciplines[kind.id]!
      : kind.defaultDiscipline;
    return {
      kind,
      pool,
      cap,
      level,
      remaining: remaining(kind, pool, s.paperStrength, level),
      atDefault: remaining(kind, pool, s.paperStrength),
      fill: fillFraction(pool, cap, s.paperStrength),
    };
  });
}

// ---- logs written before kinds of supply ---------------------------------

/**
 * The fields a formation carried before supply had kinds, and what they became.
 *
 * They held a number against a maximum, in no stated unit. The only maxima the game ever
 * wrote were these, so a pool is read as a fraction of them and a different maximum — a
 * referee giving a division a longer baggage train — as a proportionally bigger cap.
 */
const LEGACY_FIELDS = [
  { pool: 'provisions', max: 'maxProvisions', kind: FOOD, usualMax: 40 },
  { pool: 'equipment', max: 'maxEquipment', kind: EQUIPMENT, usualMax: 30 },
] as const;

const legacyNumber = (v: unknown): number | undefined =>
  typeof v === 'number' && Number.isFinite(v) ? v : undefined;

/**
 * A formation or a report as the log holds it, brought to the shape with kinds.
 *
 * The log is append-only, so a unit added last month still says `provisions: 40`. That is
 * read here, on the way into state, rather than rewritten: what the event said is
 * unchanged, only how it is held. A record that already has `supplies` is passed through
 * with its sparse maps filled in.
 */
export function upgradeSupplied<T extends { readonly paperStrength: number }>(
  raw: T,
): T & Supplied {
  const r = raw as T & Partial<Supplied> & Record<string, unknown>;
  if (r.supplies !== undefined) {
    return { ...r, supplies: r.supplies, supplyCaps: r.supplyCaps ?? {}, disciplines: r.disciplines ?? {} };
  }
  const out: Record<string, unknown> = { ...r };
  const supplies: Record<string, number> = {};
  const supplyCaps: Record<string, number> = {};
  for (const l of LEGACY_FIELDS) {
    const pool = legacyNumber(r[l.pool]);
    const max = legacyNumber(r[l.max]) ?? l.usualMax;
    delete out[l.pool];
    delete out[l.max];
    if (pool === undefined) continue;
    const cap = (l.kind.defaultCap * max) / l.usualMax;
    if (max > 0 && max !== l.usualMax) supplyCaps[l.kind.id] = cap;
    supplies[l.kind.id] = max > 0 ? (pool / max) * poolFor(l.kind, cap, r.paperStrength) : 0;
  }
  return { ...(out as T), supplies, supplyCaps, disciplines: {} };
}

/** A pool or cap edit: by kind id, merged into what the formation already has. */
export interface SupplyChanges {
  readonly supplies?: Readonly<Record<string, number>>;
  readonly supplyCaps?: Readonly<Record<string, number>>;
}

/**
 * A referee's edit as the log holds it, brought to the shape with kinds.
 *
 * An old edit could set a pool, its maximum, or both, against the formation as it then
 * stood. Read against the formation as it now stands, which is the same formation: the
 * cap it has now is the maximum it had then, scaled.
 */
export function upgradeSupplyChanges<C extends object>(
  changes: C,
  unit: Supplied,
): Omit<C, 'provisions' | 'maxProvisions' | 'equipment' | 'maxEquipment'> & SupplyChanges {
  const c = changes as C & SupplyChanges & Record<string, unknown>;
  if (!LEGACY_FIELDS.some((l) => l.pool in c || l.max in c)) return c;

  const out: Record<string, unknown> = { ...c };
  const supplies: Record<string, number> = { ...(c.supplies ?? {}) };
  const supplyCaps: Record<string, number> = { ...(c.supplyCaps ?? {}) };
  const strength = legacyNumber(c.paperStrength) ?? unit.paperStrength;
  for (const l of LEGACY_FIELDS) {
    const pool = legacyNumber(c[l.pool]);
    const newMax = legacyNumber(c[l.max]);
    delete out[l.pool];
    delete out[l.max];
    let cap = capOf(l.kind, unit.supplyCaps);
    const max = newMax ?? (cap / l.kind.defaultCap) * l.usualMax;
    if (newMax !== undefined) {
      cap = (l.kind.defaultCap * newMax) / l.usualMax;
      supplyCaps[l.kind.id] = cap;
    }
    if (pool !== undefined) {
      supplies[l.kind.id] = max > 0 ? (pool / max) * poolFor(l.kind, cap, strength) : 0;
    }
  }
  if (Object.keys(supplies).length > 0) out.supplies = supplies;
  if (Object.keys(supplyCaps).length > 0) out.supplyCaps = supplyCaps;
  return out as Omit<C, 'provisions' | 'maxProvisions' | 'equipment' | 'maxEquipment'> &
    SupplyChanges;
}
