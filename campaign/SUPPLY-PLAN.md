# Campaign phase 3: supply

Phase 2 gave commanders a fog to command through. This phase gives them something to
run out of. The design below was settled in conversation on 2026-12-01; the numbers in
it are starting points to tune in play, and every one of them is config.

Source for the rules is *Vol de l'Aigle* (Booklet 1 §VI-5, §VI-6, §IX, and the
Umpire Reference V4), taken where it fits and departed from where a computer makes a
pencil-and-paper abstraction unnecessary. Departures are marked.

## Scope

**v1 (this plan):** supply kinds, unit pools and caps, consumption, forage from hex
carrying capacity, ravaging and seasonal recovery, ration and ammunition discipline,
the empty rules, garrisons, and the referee's combat-hours entry.

**v2 (issue #167, not this plan):** depots, convoys, lines of communication, capture and
plunder, baggage-train capture. A depot is one more source feeding a pool at midnight,
so v2 adds to v1 without changing it.

**Out of scope:** NPC personalities choosing discipline (they need the personality
layer), troop effects of over-capacity such as disease, and combat itself.

---

## Decisions taken

| Question | Decision |
|---|---|
| What kinds of supply exist | **Whatever the scenario registers.** Napoleonic registers `food` and `equipment`; fuel, water and mana are the same machinery with different rules |
| Unit of storage | **Absolute**: soldier-days of food, soldier-hours of combat. Not VdA's percentage — see below |
| What a player sees | Days of food, hours of combat. Nobody does arithmetic |
| Capacity | **Per unit**, defaulted from the kind, overridden in the order of battle. A long baggage train is a bigger cap |
| Discipline | **Unit state**, persisting until changed, flagged in every status report while not normal |
| Discipline cascade | A corps's setting passes to the formations **physically attached** to the one its commander rides with. Anyone else needs an order |
| Recovering from fatigue | **Only on full rations or better.** Generous rations recover a little faster |
| Running out of food | The unit drops to **starving** rations on its own: heavy fatigue; on contact it disengages, or surrenders if broken (VdA) |
| Who sets an NPC's discipline | The referee, until the personality layer exists |
| Forage | From the **carrying capacity** of the hexes a formation stands on, in some formations only |
| Over capacity | Taking the surplus does no harm. **Taking the growers' own food is what ravages a hex.** No direct effect on the troops |
| Recovery | Seasonal and slow: 20% a month in good months, nothing in lean. Ravaged is near-permanent at campaign scale |
| Garrisons | A detached **division** on a garrison posting. Fed like any other formation: the posting gives it no food |
| Billets | **Occupation is billeting**: spread through the villages, living off the district. Towns feed nobody outright; a town's people add to its hex's reserve |
| When food is spent | Once a campaign day: at the hour a formation makes camp, or at midnight if it made none |
| Pickets | Not game entities. Anything smaller than a division is recon-zone detail or narrative |
| Empty | Rules per kind, applied when contact happens — not daily attrition |

### Why absolute pools rather than VdA's percentages

VdA keeps food and ammo as a percentage of an unstated 100%. That is right at a table
and wrong in an engine:

- A percentage is not conserved. A division that loses a third of its men keeps "60%
  food" though the same bread now feeds fewer mouths.
- Merging and splitting divisions needs a weighted average instead of a sum.
- Depot stocks and convoy loads have to be absolute anyway.
- Fatigue is already kept in hours.

Percentages survive where VdA uses them — the combat modifier bands — as a value derived
on demand: `fill = pool / (cap × mouths)`.

---

## Supply kinds

A kind is config, registered by the scenario. The engine knows nothing about bread.

```ts
interface SupplyKind {
  readonly id: string                   // 'food'
  /** Copy-file keys, not strings: "rations", "days". */
  readonly label: string
  readonly displayUnit: string
  /** Per mouth, per … — any that apply. */
  readonly consumption: {
    readonly perDay?: number            // food, water
    readonly perCombatHour?: number     // equipment
    readonly perKmMarched?: number      // fuel
  }
  /** Per-mouth cap when the order of battle does not set one. */
  readonly defaultCap: number
  /** Which hex capacity this kind forages from, if any. Equipment and mana do not. */
  readonly forage: { readonly from: HexStockId } | null
  readonly disciplines: Readonly<Record<string, Discipline>>
  readonly defaultDiscipline: string
  /** Combat modifier by fill band, lowest band first. */
  readonly fillBands: readonly { readonly upTo: number; readonly dice: number }[]
  readonly onEmpty: EmptyRule
}

interface Discipline {
  readonly consumption: number          // multiplier: 0.5 is half rations
  readonly combatDice: number           // recorded now, applied when combat exists
  readonly fatiguePerMarchHour: number  // added to the fatigue table
  readonly moralePerDay: number         // at midnight
  /** Multiplier on the fatigue a resting unit sheds. 0 below full rations. */
  readonly fatigueRecovery: number
}

type EmptyRule =
  | { readonly kind: 'cannot_fight' }   // equipment: every contact is a disengagement
  /** Food: the unit is put on this discipline level until the pool is above zero again. */
  | { readonly kind: 'force_discipline'; readonly level: string }

interface Discipline {
  // ...as above, plus:
  /** Fatigue a day whatever the unit does — men falling out, not men marching. */
  readonly fatiguePerDay: number
  /** What contact with an attacking enemy does. Null: nothing special. */
  readonly onContact: 'disengage_or_surrender_if_broken' | null
  /** Only the engine and the referee may set it. No commander orders their men to starve. */
  readonly forcedOnly: boolean
}
```

### The Napoleonic registration

| | `food` | `equipment` |
|---|---|---|
| Measured in | soldier-days | soldier-hours of combat |
| Consumption | 1 per mouth per day | 1 per mouth per combat hour |
| Default cap | 7 days | 20 hours (VdA's 5% an hour) |
| Forages from | `food` hex capacity | — |
| Empty | forced onto `starving` | cannot fight (VdA §VI-5) |

| Rations | × | Dice | Fatigue/march h | Fatigue/day | Rest recovery | Morale/day | On contact |
|---|---|---|---|---|---|---|---|
| starving | 0 | −3 | +2 | +5 | none | −5 | disengages; **surrenders if broken** |
| quarter | 0.25 | −2 | +1 | 0 | none | −3 | — |
| half | 0.5 | −1 | +0.5 | 0 | none | −1 | — |
| full | 1 | 0 | 0 | 0 | ×1 (−20 a day) | 0 | — |
| generous | 1.5 | 0 | 0 | 0 | ×1.25 (−25 a day) | +2 | — |

Rest recovery multiplies the existing camp rule (−20 fatigue a day of rest). Hungry men
do not get their strength back however long they sit, so a division on short rations
that halts to rest only stops getting worse.

**Starving** follows VdA §VI-6: attacked, a starving unit with morale left disengages;
one whose morale is broken surrenders. The engine puts a unit
on it at the midnight its food runs out. The unit goes back to its earlier level at the
first midnight it has food again: forage, a depot in v2, or the referee. The referee can
also set it outright, for a siege. A commander cannot order it.

| Ammunition | × | Dice |
|---|---|---|
| strict | 0.7 | −1 |
| normal | 1 | 0 |
| free | 1.5 | +1 |

### The combat modifier reproduces VdA exactly

VdA's 5×5 efficacy table (Booklet 1, "combat efficacy", read at the start of a battle) looks like a
two-way interaction, but it is separable. Give each kind −1, −½, 0, +½, +1 for fill
bands 0–20, 21–40, 41–60, 61–80, 81–100%, sum the kinds, round half away from zero —
all 25 cells come out as printed. So per-kind `fillBands` lose nothing, and a third
kind adds its own column. **A test pins all 25 cells.**

The modifier is read at the start of a battle and held for its length, as VdA does.
Until combat exists it is shown to the referee on the unit, beside the discipline dice.

---

## Units

The four fixed fields become maps keyed by kind.

```ts
interface Unit {
  // replaces provisions, maxProvisions, equipment, maxEquipment
  readonly supplies: Readonly<Record<string, number>>     // pool, absolute
  readonly supplyCaps: Readonly<Record<string, number>>   // per mouth
  readonly disciplines: Readonly<Record<string, string>>  // kind → level
}
```

- **Mouths** are paper strength: the missing and ill are off the rolls and off the
  bread. `presentUnderArms` is for fighting, not eating.
- **Pooled.** Casualties leave their rations behind; the survivors' days go up. That is
  the simpler model and matches a division's waggons.
- **Days shown** = `pool / (mouths × consumption × discipline)` — at the current
  discipline, so half rations visibly doubles the number.
- **Patrols** carry nothing, as now.
- `isStarving` goes. Under v1 a starving division still marches (VdA) — what it cannot
  do is stand when attacked. **This changes current behaviour**, where zero provisions
  stops a column.

### Migration

The log is append-only, so old events keep their old fields. The reducer reads
`provisions`/`maxProvisions` and `equipment`/`maxEquipment` on a legacy unit as a fill
fraction and writes `food` and `equipment` pools at the kind's default cap — the same
pattern as stored configs filling rules they were created without. `UnitStatChanges`,
the order-of-battle YAML and the unit editor move to per-kind fields; the YAML accepts
the old keys for one release with a warning.

---

## Hex carrying capacity

Every hex can feed some number of mouths a day. Exceeding that ravages it.

```ts
interface HexStock {
  /** Soldier-days a day the hex can spare without harm: the surplus. From the world. */
  readonly surplus: number
  /** Soldier-days a day held back to feed the growers. Can be taken; taking it ravages. */
  readonly reserve: number
  /** 0..1, what is left of both. State, in the log. */
  readonly state: number
}
```

**Two tiers, from worldgen.** `world.json` carries `rural_population` per hex: the
generator sizes it as the share of the yield that stays on the farm, `1 − s`, where `s`
is `marketable_surplus_fraction` (also in the world's metadata). So a hex's **reserve**
is its growers, and its **surplus** is the growers × `s / (1 − s)` — two thirds of the
reserve at the default 0.40. Foraging takes the surplus first, which does no harm. Past
that, troops can **confiscate the growers' reserve**: the food is there, and taking it is
what ravages the hex. Past both, there is nothing to find. Both tiers are scaled by
`forageYieldMultiplier` in campaign config. Built in `hexstock.ts`; `HexStock.state` is
held sparsely in `CampaignState.hexStock`, absent meaning whole.

**Calibration target, not derivation.** Daily surplus alone is far too small — a column
forages from the barns, not from this morning's milk. The multiplier is set so VdA's
rule holds: a division in march column across rich friendly country finds its day's
food. That is a test with a generated world, not a constant chosen by eye.

**Calibrated (step 9): `forageYieldMultiplier` = 24.** VdA's forage table: a day's food
is 10 points; friendly rich country gives 10 a day, hostile rich 5, poor 1. Since a
formation eats when it makes camp, the test is an 8,000-strong division camped (rest,
reach 1) and taking surplus only. "Rich" is the best tenth of the map's ground for it,
"poor" the worst quarter. Measured on three organic worlds (32, 64 and 96 hexes a side):

| Multiplier ×1 | best tenth | median | worst quarter |
|---|---|---|---|
| rest, surplus / need | 0.042–0.048 | 0.010–0.022 | 0.003–0.009 |
| occupation, surplus / need | 0.18–0.21 | 0.06–0.12 | 0.02–0.07 |

So ×24 gives a full day in rich country on all three worlds, 7–22% in poor (the rules'
10%), and a quarter to a half in the middle. Occupation feeds a division in full on
middling ground and several times over on rich — it is the feeding formation, as VdA
means it. `townForageShare` stays 0.25: at ×24 a town holds about six days of its
people's food. Not modelled: friendly against hostile country (VdA's 10 against 5);
here hostile country is the referee forbidding or allowing confiscation.
`midnight.test.ts` holds the rule on the fixture world.

### Who forages, and how much

- **Forage reach, not footprint.** Foraging parties go out from where the troops stand,
  so each formation has a reach in hexes, and a formation forages from every hex within
  that reach of its footprint. The footprint itself (`occupied()`) is unchanged. Only
  occupation also uses its zone for recon and contact (see Occupation). This matters because occupation's footprint is the
  *smallest* — it folds the column into an eighth — and foraging from the footprint
  would make marching feed better than occupying. Defaults, in config:

  | Formation | Reach | 10,000 men forage from about |
  |---|---|---|
  | march | 0 — the road only; no time to send parties out | the column, ~10 hexes |
  | rest | 1 | 7 hexes around a one-hex camp |
  | occupation | 3 | 37 hexes — VdA's 5 × 10 km |
  | battle, rout | none | — |

  Occupation is the best way to feed an army and its cost is VdA's: a day to go in, a
  day to come out, no fighting value while in it.
- **The `foraging` trait** is the permission to forage on the march and at rest. Every
  formation forages in occupation, trait or no (`forageWithoutTrait`, user's call
  2026-12-02): every army requisitioned where it was quartered, and what set the French
  apart was living off the country while moving. The demo's French divisions carry it.
- **Demand** on a hex is the mouths standing on it × their ration multiplier. Double
  rations is double the mouths, as far as the farms can tell.
- **Parties go where the food is.** A formation asks each hex in its reach in proportion
  to what that hex holds, not evenly: spread evenly, a reach that took in barren ground
  asked it for bread, and occupation fed worse than march beside rich farms. The whole
  reach's surplus is taken first; only what is still wanted goes to the reserve. A hex
  two formations reach gives what it has, shared by what each asked. Forage covers the
  day's need and no more; any shortfall comes out of the pool. **It never refills the
  wagons, even in occupation** (decided 2026-12-01): an army living off the land eats
  today's bread, and restocking is the depots' and convoys' job, in v2.
- **Confiscation ravages.** The share of what was taken that came out of
  `reserve × state` lowers `state` in proportion. Taking only surplus never does. Soft:
  no direct effect on the troops; tomorrow's forage is the cost.
- **Scenario modifiers** scale both tiers by region and side: none in your own country,
  half in guerrilla country, zero after scorched earth. A scenario can also forbid
  confiscation outright, for an army under orders not to strip a friendly province.

### Recovery

At midnight, hexes no formation is standing on recover by `recoveryPerMonth[month] / 30`:
20% a month in good months (April to October by default), nothing in lean. The campaign
gains a `startDate` in config; hour zero of the clock is midnight at its start, and the
month is read off the clock (`calendar.ts`). Which months are good is scenario config.
Each midnight's recovery is written down as `hexes_recovered`, with every hex's new
share, so a later change to the rate cannot rewrite a campaign already played.

---

## A day's food

Each formation eats once a campaign day (day 0 is hour 0 to 24): **at the hour it makes
camp**, foraging round the camp, or, if it made no camp that day, at the midnight that
ends it, where it stands. `day_supplied` carries the `day`, and the reducer keeps it as
`Unit.fedDay`, so a formation that camped at 18:00 is not fed again at midnight, and one
that marched through the night and camped at 02:00 eats for the new day then. A camp
that lasts all day eats at the midnight that ends it. Old logs' events have no `day` and
are read as they were.

Per formation, in id order, each step its own recorded event — the reducer infers nothing:

1. **Consume.** `perDay` kinds, mouths × discipline multiplier.
2. **Forage.** From the hexes in its reach, if its formation and traits allow.
3. **Ravage.** One `hex_stock_drawn` with every hex whose reserve was taken.
4. **Discipline effects.** Morale and fatigue per day.

Built in `midnight.ts`. Each formation's night is one `day_supplied` event: what came
from its pool, what from the land, what went unmet, and the morale and fatigue change.
5. **Raise a decision** the first midnight a kind falls under its `lowAt` (food: two
   days) — `supply_low`, which replaces the never-raised `out_of_provisions`.
6. **Empty rules.** A formation that cannot be fed in full at the level it was ordered
   to eats what there is and goes on `starving` (`discipline_forced`, `forced: true`); the
   level it was on is kept in `Unit.forcedFrom`. The first night it can be fed in full it
   goes back to that level. Its need is always worked at the ordered level, so a starving
   division still forages for a full day. An order given while starving changes
   `forcedFrom`, not the level: it takes effect when food comes.

   On contact, the referee's `enemy_contact` decision carries `context.supply` when a rule
   applies: `onContact` (starving: disengage, or surrender if `broken`) and `cannotFight`
   (kinds at zero whose empty rule is `cannot_fight`, such as equipment). The campaign
   layer does not fight, so the referee acts on it.

Then hexes recover. Fatigue-per-march-hour from discipline is added where the fatigue
table is charged, not here.

## Combat hours, by hand

Until combat exists the referee enters it: `record_combat { unitId, hours }`, logged as
`combat_fought` with what it used. It charges
`perCombatHour` kinds at the unit's ammunition discipline and adds VdA's +1 fatigue an
hour. One command rather than a stat edit, so the log says *a fight happened* rather
than *a number changed*.

## Garrisons

- A garrison is a **division on a garrison posting** at a settlement, not a unit kind.
  **The `garrison` unit kind is retired**: an old log's or snapshot's garrison reads as
  infantry posted where it stands. The posting is its own state (`CampaignState.postings`,
  unit → town hex), not a march task, because tasks are marches. `post_garrison` and
  `recall_garrison` are the referee's. A division on the march can't be posted. Marching
  a garrison out, or putting it somewhere else by hand, recalls it, in the log.
  Only a division may be posted; anything smaller is a picket (soft, so the referee can
  insist).
- A garrison eats like any other formation: the posting gives it no food of its own. In
  occupation it lives off the district round the town, as anyone would.
- Besieged with no stores: surrenders the day after food runs out (VdA, sieges). The siege
  arrives with combat; the rule is recorded here so the field exists.

## Discipline orders

- `set_discipline { unitId, supply, level, cascade }`, logged as `discipline_set` with
  every formation it reached. Referee, or the commander riding with the unit; the server
  holds a commander to their own formation, always cascades, and refuses `starving`.
  The engine treats a forced-only level as a soft violation, so the referee can impose it.
- **Cascade:** set by a commander, it reaches the formation they ride with and every
  subordinate formation **physically attached** to it. Attached means columns touching,
  the same test that makes despatches free between neighbours. It passes on through
  touching subordinates in turn. A division detached two hours down the road is not
  attached, and needs the order by rider like any other. Peers are never reached, even
  when touching. Subordinate means the chain of command — formations ridden by commanders
  who answer to one riding with this formation — not `parentUnitId`, which marks a patrol.
- **Reminders:** every `UnitReport` carries the disciplines that are not the default,
  and the commander's formations panel shows them beside the days.

## Display

Copy in `copy.ts`. Built in step 8:

- **Unit panel:** per kind, days or hours left with the level when it is not the usual
  one; `Supply in battle` (band dice plus each level's dice); a starving note naming the
  level it goes back to; the town it garrisons.
- **Rations and ammunition panel:** a commander's for the formation they ride with (no
  `starving`, always passed down); the referee's for any formation, with a pass-down
  switch.
- **Fighting and garrisons panel** (referee): record hours of fighting; post or recall a
  garrison.
- **Decision queue:** `supply_low` says the kind and what is left; `enemy_contact` adds the
  starving or out-of-ammunition rule.
- **Map:** a `Foraged country` layer, a brown wash darker the less is left. The view sends
  every ravaged hex to the referee. A commander gets what they can see now, live, and
  the rest as they last saw it (`CommanderKnowledge.stockSeen`, kept by `stock_seen`
  events), so their own foraging stays on their map and the enemy's later foraging there
  does not reach it.
- **Clock:** the calendar date beside the day and hour.

---

## Steps

1. **Kinds and config.** `supply.ts`: the types, the Napoleonic registration, the
   band arithmetic. Tests: the 25 VdA cells; days-remaining under each discipline.
2. **Unit migration.** Maps replace fixed fields; legacy replay; stat edits; YAML; editor.
   Tests: an old log replays to the same campaign with pools.
3. **Calendar and hex stock.** Start date, season, `rural_population` read in, capacity,
   state in `CampaignState`. Tests: capacity from a generated world; recovery by season.
4. **Midnight tick.** Consume, forage, ravage, morale, low-supply decisions. Tests:
   occupation feeds better than march, march about as well as rest; overdraw ravages;
   same log same state.
5. **Discipline and combat hours.** Commands, cascade, fatigue hooks: the march-hour
   cost, and rest recovery only on full rations or better. Tests: no recovery on half
   rations, faster on generous; cascade
   reaches touching subordinates, stops at a detached one and at a touching peer.
6. **Garrisons and occupation.** Posting task, kind retirement, capacity rule; the
   occupation zone for recon and contact. Tests: an occupying division sees an enemy at
   the zone's edge, and is found by one entering any hex of it.
7. **Empty rules.** Replace `isStarving` with the `starving` level and its contact rule.
   Tests: a starving division marches; on contact it disengages, and surrenders only if
   broken; a commander cannot order it; food restores the earlier level.
8. **Interface.** Unit panel, reports, editor, referee hex layer. Leakage tests: a
   commander's payload carries no stock for a hex they have no formation on.
9. **Calibrate.** `forageYieldMultiplier` against VdA's rich-country rule on a
   generated world.
10. **Docs.** `docs/CAMPAIGN.md` rules section; the v2 depots issue is #167.

## Occupation

Keeps VdA's cost: **a full day to enter and a full day to leave.** It no longer means
"eats nothing". It means foraging parties spread three hexes out, which is why it
feeds best of all the formations.

**Recon and contact use the zone, both ways.** The men are quartered in every hex of
the zone. So the division sees to the zone's edges, and an enemy entering any hex of
the zone has found it. With no fighting value, it must then disengage. Its recon zone
is the occupation zone, not footprint plus one, and a Scout division adds its usual hex
beyond the edge. Contact and exposure read the zone too.

Built: `reconZone` reads the zone (radius = occupation's forage reach, so the zone it
forages, sees and is found in cannot drift apart), and `exposedHexes` is what an enemy's
recon and a rider's interception test against. Forage reach, the zone and recon all stop
at a river nobody can cross.

**Despatches stay at headquarters.** They are sent and received where the staff is, so
the "columns touching" test for free despatches and the ration cascade reads the
footprint, not the zone. Orders to attached formations are instant, as for any
touching column: they arrive within a fraction of an hour, which is not worth timing.

## Settled questions

Raised 2026-12-01 after step 6; decided by the user after step 8:

- **Billeting.** Occupation is billeting — VdA's formation for spreading through the
  villages and living on the inhabitants, as cantonments did. Historically a division was
  fed by the district, not by a town of two thousand. So no town feeds anyone outright,
  and garrisons are treated as any other formation. A town's people do add what their
  households and merchants hold: `townForageShare` (0.25, tuned in step 9) of a grower
  each, to the hex's **reserve** only — none of it was grown there, and taking it ravages
  the town.
- **Ravaging.** Unchanged: the surplus is a daily flow, and only taking the growers'
  reserve ravages. The barns are not a store that runs out.
- **When rations are spent.** At the camp hour, or midnight for a formation that made no
  camp. See A day's food.
- **A starving formation's foraging.** Unchanged: it forages at the level it was ordered
  to, so one on generous rations still asks the country for 1.5×.

Settled: the harvest split was a stale comment in worldgen. The code gives the growers
`1 − s` of the yield, and the comment now says so.
