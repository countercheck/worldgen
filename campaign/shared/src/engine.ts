/**
 * Commands in, events out.
 *
 * The engine is the only place validation and mutation meet, and it keeps them apart even
 * here:
 *
 *   check(cmd, state, world)      -> Violation[]   pure, mutates nothing
 *   decide(cmd, state, world, rng) -> EventPayload[] pure given rng, mutates nothing
 *   reduce(state, event)          -> state          pure, total, no rng
 *
 * `apply` runs them in that order and stops at the first refusal, so nothing is written
 * when a command is rejected. That is the whole of the "variable rule enforcement"
 * requirement: strictness and `force` change only whether `check`'s result stops the
 * command, and never what `decide` or `reduce` do.
 *
 * Referee commands are the second override route and a deliberately different one.
 * `force` says "do this move anyway"; a referee command says "this is not a move". Their
 * checks return only hard violations, because no movement rule applies to a teleport in
 * the first place. Both routes are logged.
 */

import { type Commander, ridersOf, wouldCycle } from './commander.js';
import { DEFAULT_CONFIG, type CampaignConfig } from './config.js';
import { riverBetween } from './crossing.js';
import { cascadeOf, combatUse } from './discipline.js';
import { mayWriteTo, planRide, type DespatchBody } from './despatch.js';
import { planMarch, roadHoursEnding } from './movement.js';
import { advance, despatchNow } from './scheduler.js';
import { contestants, type Task } from './task.js';
import type {
  EventPayload,
  Faction,
  LoggedEvent,
  UnitStatChanges,
  UnitStatSet,
  WorldRef,
} from './events.js';
import { unitStatChangesOf, unitStatProblems } from './stats.js';
import { byCommander, REFEREE, type Actor } from './events.js';
import { key, type Hex } from './hex.js';
import { rngFor, type Rng } from './rng.js';
import {
  bypassed,
  CODES,
  hard,
  refuses,
  RuleViolation,
  soft,
  type Strictness,
  type Violation,
} from './ruling.js';
import { configAt, EMPTY_STATE, patrolsOf, reduce, type CampaignState } from './state.js';
import {
  daylightProblems,
  standingOrdersOf,
  standingOrdersProblems,
  type StandingOrders,
} from './standing.js';
import { hasTrait, isDivision, isPatrol, type Formation, type Unit } from './unit.js';
import { hexAt, type World } from './world.js';

export type Command =
  | {
      readonly kind: 'create_campaign';
      readonly name: string;
      readonly world: WorldRef;
      readonly seed: number;
      readonly startHours?: number;
    }
  | { readonly kind: 'add_faction'; readonly faction: Faction }
  | { readonly kind: 'add_commander'; readonly commander: Commander }
  | { readonly kind: 'remove_commander'; readonly commanderId: string }
  | {
      readonly kind: 'reassign_commander';
      readonly commanderId: string;
      readonly unitId?: string;
      readonly superiorId?: string | null;
    }
  /**
   * Call an officer something else: a misspelling put right, or a name the referee has
   * only now settled on. A formation is renamed through `set_unit_stats`.
   */
  | { readonly kind: 'rename_commander'; readonly commanderId: string; readonly name: string }
  | { readonly kind: 'add_unit'; readonly unit: Unit }
  | { readonly kind: 'remove_unit'; readonly unitId: string }
  | {
      readonly kind: 'advance_clock';
      readonly hours: number;
      /** Stop at the first discovery a referee wants to see, rather than at the hour. */
      readonly untilDecision?: boolean;
    }
  /**
   * A despatch: prose, and whatever sightings go with it, on a rider.
   *
   * One of the three commands a commander issues themselves. Everything else is the referee's.
   */
  | {
      readonly kind: 'send_despatch';
      readonly from: string;
      readonly to: string;
      readonly body: DespatchBody;
      /** Waypoints the sender insists their rider takes — around pickets, say. */
      readonly via?: readonly Hex[];
      readonly forwardedFrom?: string;
    }
  /**
   * A note to the referee, out of the game.
   *
   * Another thing a commander may do. No rider, no delay, nothing to intercept: it is a
   * player talking to the person running the game — a question about the rules, a
   * request for a ruling, "I think my division should have seen that" — so it arrives
   * at once, as an alert in the referee's queue, and nobody else ever sees it.
   */
  | { readonly kind: 'write_to_referee'; readonly from: string; readonly text: string }
  /** The referee, having read a despatch, sets a formation marching. */
  | {
      readonly kind: 'set_task';
      readonly unitId: string;
      readonly destination: Hex;
      readonly via?: readonly Hex[];
      /** The despatch they were reading. The paper trail from prose to march. */
      readonly fromDespatchId?: string;
    }
  | { readonly kind: 'clear_task'; readonly unitId: string }
  | {
      readonly kind: 'resolve_decision';
      readonly decisionId: string;
      readonly note?: string;
      /**
       * On a contested hex, the formation the referee gives it to. Ignored elsewhere.
       *
       * Optional because most decisions have nothing to rule between, and because a
       * referee may deliberately deal with a contest without settling it — the columns
       * then meet again and ask again, which is the honest outcome of not deciding.
       */
      readonly favouring?: string;
    }
  /**
   * The referee orders a change of formation: form for battle, make camp, occupy a town.
   *
   * Making camp at the end of a day happens by itself, and breaking it to march happens by
   * itself; everything else is a decision somebody makes, which means the referee.
   */
  | { readonly kind: 'set_formation'; readonly unitId: string; readonly formation: Formation }
  /**
   * Send a patrol out from a formation.
   *
   * The referee's, like every order. A patrol is twenty troopers with a parent, and the
   * parent is what makes it worth having: what the patrol sees is what that formation's
   * commander comes to know, and it is recalled to the division it came from.
   */
  | {
      readonly kind: 'detach_patrol';
      readonly unitId: string;
      /** Where it starts. Defaults to its parent's head. */
      readonly at?: Hex;
      readonly patrolId?: string;
      readonly name?: string;
    }
  | { readonly kind: 'teleport_unit'; readonly unitId: string; readonly column: readonly Hex[] }
  /**
   * Referee: a patrol answers to another formation of its side from now on.
   *
   * Its reports go to that formation's commander, and it counts against that formation's
   * free patrols for the next one sent out. It is not charged again for being moved.
   */
  | { readonly kind: 'reassign_patrol'; readonly unitId: string; readonly parentUnitId: string }
  | { readonly kind: 'reveal'; readonly commanderId: string; readonly coords: readonly Hex[] }
  | { readonly kind: 'conceal'; readonly commanderId: string; readonly coords: readonly Hex[] }
  | { readonly kind: 'set_unit_stats'; readonly unitId: string; readonly changes: UnitStatChanges }
  /** Referee: this ground is being fought over, and open-country rules stop applying. */
  | { readonly kind: 'declare_battle'; readonly coords: readonly Hex[] }
  | { readonly kind: 'end_battle'; readonly coords: readonly Hex[] }
  /** Referee: the sun rises and sets at these hours of the day, from now on. */
  | { readonly kind: 'set_daylight'; readonly sunriseHour: number; readonly sunsetHour: number }
  /**
   * When a formation's head may be on the road. Null lifts every limit.
   *
   * The other thing a commander may do besides write, and only for the formation they ride
   * with — the server holds them to that. It is not an order carried to anyone: it is how
   * they run their own march day, and everyone else's goes by despatch.
   */
  | {
      readonly kind: 'set_standing_orders';
      readonly unitId: string;
      readonly orders: StandingOrders | null;
    }
  /**
   * Put a formation on a ration or ammunition level: half rations, strict ammunition.
   *
   * With `cascade` (the default) it reaches every subordinate formation physically
   * attached to it as well — see `cascadeOf`. A commander may give it only to the formation
   * they ride with, and the server holds them to that and to the cascade; anyone further
   * off gets it by despatch.
   */
  | {
      readonly kind: 'set_discipline';
      readonly unitId: string;
      /** The kind of supply, by id: `food`. */
      readonly supply: string;
      readonly level: string;
      readonly cascade?: boolean;
    }
  /**
   * Referee: this formation fought for this many hours.
   *
   * By hand until combat exists. One command rather than a stat edit, so the log says a
   * fight happened rather than that a number changed.
   */
  | { readonly kind: 'record_combat'; readonly unitId: string; readonly hours: number }
  /**
   * Referee: post this division as the garrison of the settlement it stands in.
   *
   * Only a division: anything smaller is a picket, and pickets are not tracked. Marching it
   * anywhere ends the posting.
   */
  | { readonly kind: 'post_garrison'; readonly unitId: string }
  | { readonly kind: 'recall_garrison'; readonly unitId: string };

export type CommandKind = Command['kind'];

/**
 * Commands that are the referee's by definition, not by override.
 *
 * These bypass no rule, because no rule applies: putting a unit somewhere without
 * marching it is not an illegal march. Their checkers return only hard violations.
 */
const REFEREE_ONLY: ReadonlySet<CommandKind> = new Set([
  'create_campaign',
  'add_faction',
  'add_commander',
  'remove_commander',
  'reassign_commander',
  'rename_commander',
  'add_unit',
  'remove_unit',
  'advance_clock',
  'teleport_unit',
  'reassign_patrol',
  'reveal',
  'conceal',
  'set_unit_stats',
  'declare_battle',
  'end_battle',
  'set_daylight',
  'record_combat',
  'post_garrison',
  'recall_garrison',
  // Tasks are the referee's, always. A commander writes prose; turning prose into a
  // march is the adjudication this whole design exists to keep in human hands.
  'set_task',
  'clear_task',
  'set_formation',
  'detach_patrol',
  'resolve_decision',
]);

export const isRefereeCommand = (c: Command): boolean => REFEREE_ONLY.has(c.kind);

export interface ApplyOptions {
  readonly actor?: Actor;
  /** Override this one command's rules. Never lifts a hard violation. */
  readonly force?: boolean;
  /** Override the campaign's strictness for this one command. */
  readonly strictness?: Strictness;
  /** The campaign's tuning. Routing, riding and the clock all need it. */
  readonly cfg?: CampaignConfig;
}

export interface Outcome {
  readonly ok: boolean;
  readonly state: CampaignState;
  readonly events: readonly LoggedEvent[];
  /** Everything `check` found, whether or not it stopped the command. */
  readonly violations: readonly Violation[];
}

const onMap = (world: World, c: Hex): boolean => hexAt(world, c) !== undefined;

/**
 * Everything wrong with a command, in a fixed order.
 *
 * Pure. It is given the state and world and returns findings; it holds no references to
 * anything it could mutate, and the tests deep-freeze both arguments to prove it.
 */
export function check( // eslint-disable-line complexity
  cmd: Command,
  state: CampaignState,
  world: World,
  cfg: CampaignConfig = DEFAULT_CONFIG,
): Violation[] {
  const v: Violation[] = [];

  const requireUnit = (id: string): Unit | undefined => {
    const u = state.units.get(id);
    if (u === undefined) {
      v.push(hard(CODES.NO_SUCH_UNIT, `there is no unit ${id}`));
    }
    return u;
  };

  const requireFaction = (id: string): void => {
    if (!state.factions.has(id)) {
      v.push(hard(CODES.NO_SUCH_FACTION, `there is no faction ${id}`));
    }
  };

  const requireCommander = (id: string): Commander | undefined => {
    const c = state.commanders.get(id);
    if (c === undefined) {
      v.push(hard(CODES.NO_SUCH_COMMANDER, `there is no commander ${id}`));
    }
    return c;
  };

  const requireOnMap = (coords: readonly Hex[], what: string): void => {
    for (const c of coords) {
      if (!onMap(world, c)) {
        v.push(hard(CODES.OFF_MAP, `${what} ${key(c)} is not on the map`));
      }
    }
  };

  switch (cmd.kind) {
    case 'create_campaign': {
      if (state.nextSeq > 0) {
        v.push(hard(CODES.MALFORMED, 'this campaign has already been created'));
      }
      if (
        cmd.world.seed !== world.seed ||
        cmd.world.width !== world.width ||
        cmd.world.height !== world.height ||
        cmd.world.layout !== world.layout
      ) {
        v.push(
          hard(
            CODES.WORLD_MISMATCH,
            'the world given does not match the world this campaign names',
          ),
        );
      }
      break;
    }

    case 'add_faction':
      if (state.factions.has(cmd.faction.id)) {
        v.push(hard(CODES.DUPLICATE_ID, `faction ${cmd.faction.id} already exists`));
      }
      // Checked here because a side is now named and coloured by hand. The colour goes
      // straight into every marker, so anything other than a hex colour is refused
      // rather than drawn as nothing.
      if (cmd.faction.id.trim() === '' || cmd.faction.name.trim() === '') {
        v.push(hard(CODES.MALFORMED, 'a side needs an id and a name'));
      }
      if (!/^#(?:[0-9a-f]{3}|[0-9a-f]{6})$/i.test(cmd.faction.color)) {
        v.push(hard(CODES.MALFORMED, `${cmd.faction.color} is not a colour`));
      }
      break;

    case 'add_commander': {
      const c = cmd.commander;
      if (state.commanders.has(c.id)) {
        v.push(hard(CODES.DUPLICATE_ID, `commander ${c.id} already exists`));
      }
      requireFaction(c.faction);
      if (!state.units.has(c.unitId)) {
        v.push(hard(CODES.NO_SUCH_UNIT, `there is no unit ${c.unitId} for ${c.id} to ride with`));
      } else if (state.units.get(c.unitId)!.faction !== c.faction) {
        // A commander cannot ride with the enemy's baggage. This one is hard because the state
        // it would produce is not merely irregular, it is unreadable: every question
        // about what they can see would have two contradictory answers.
        v.push(
          hard(
            CODES.WRONG_FACTION,
            `${c.id} is ${c.faction} but ${c.unitId} is not`,
          ),
        );
      }
      if (c.superiorId !== null) {
        const superior = state.commanders.get(c.superiorId);
        if (superior === undefined) {
          v.push(hard(CODES.NO_SUCH_COMMANDER, `there is no commander ${c.superiorId}`));
        } else if (superior.faction !== c.faction) {
          v.push(hard(CODES.WRONG_FACTION, `${c.id} cannot answer to the other side`));
        }
      }
      break;
    }

    case 'remove_commander': {
      const c = requireCommander(cmd.commanderId);
      // Soft: a commander can be killed, captured or simply sacked, and the formation is
      // then leaderless until somebody is appointed — a real situation and the referee's to
      // create. It is flagged rather than refused because the state is readable, merely
      // irregular: nobody can order that formation and nobody can report for it until the
      // vacancy is filled.
      if (c !== undefined && ridersOf(state, c.unitId).every((r) => r.id === c.id)) {
        const unit = state.units.get(c.unitId);
        v.push(
          soft(
            CODES.UNIT_UNCOMMANDED,
            `${unit?.name ?? c.unitId} would be left with nobody to command it`,
          ),
        );
      }
      break;
    }

    case 'rename_commander':
      requireCommander(cmd.commanderId);
      // Hard: an officer with no name cannot be addressed, appointed under or written to,
      // and every list that shows them would show a gap.
      if (typeof cmd.name !== 'string' || cmd.name.trim() === '') {
        v.push(hard(CODES.MALFORMED, 'an officer has to be called something'));
      }
      break;

    case 'reassign_commander': {
      const c = requireCommander(cmd.commanderId);
      if (c !== undefined) {
        if (cmd.unitId !== undefined) {
          const unit = state.units.get(cmd.unitId);
          if (unit === undefined) {
            v.push(hard(CODES.NO_SUCH_UNIT, `there is no unit ${cmd.unitId}`));
          } else if (unit.faction !== c.faction) {
            v.push(hard(CODES.WRONG_FACTION, `${c.id} cannot ride with ${cmd.unitId}`));
          }
        }
        if (cmd.superiorId !== undefined && cmd.superiorId !== null) {
          const superior = state.commanders.get(cmd.superiorId);
          if (superior === undefined) {
            v.push(hard(CODES.NO_SUCH_COMMANDER, `there is no commander ${cmd.superiorId}`));
          } else if (superior.faction !== c.faction) {
            v.push(hard(CODES.WRONG_FACTION, `${c.id} cannot answer to the other side`));
          } else if (wouldCycle(state, cmd.commanderId, cmd.superiorId)) {
            // Hard, and worth its own code: a loop in the chain of command makes every
            // tree walk in the engine non-terminating, and the state that produced it
            // cannot be drawn, ordered through, or reasoned about at all.
            v.push(
              hard(
                CODES.COMMAND_CYCLE,
                `${cmd.superiorId} already answers to ${cmd.commanderId}`,
              ),
            );
          }
        }
      }
      break;
    }

    case 'add_unit': {
      if (state.units.has(cmd.unit.id)) {
        v.push(hard(CODES.DUPLICATE_ID, `unit ${cmd.unit.id} already exists`));
      }
      requireFaction(cmd.unit.faction);
      if (cmd.unit.column.length === 0) {
        v.push(hard(CODES.MALFORMED, `unit ${cmd.unit.id} has no position`));
      }
      requireOnMap(cmd.unit.column, `unit ${cmd.unit.id} column hex`);
      // Soft: the rules set a floor on a division, but a referee modelling a battered
      // remnant or a scenario's oddity should be able to place one under it.
      if (isDivision(cmd.unit) && cmd.unit.paperStrength < cfg.minDivisionPaperStrength) {
        v.push(
          soft(
            CODES.UNIT_TOO_SMALL,
            `a division is at least ${cfg.minDivisionPaperStrength} paperStrength; ` +
              `${cmd.unit.id} has ${cmd.unit.paperStrength}`,
          ),
        );
      }
      break;
    }

    case 'remove_unit':
      requireUnit(cmd.unitId);
      break;

    case 'advance_clock':
      if (!Number.isFinite(cmd.hours)) {
        v.push(hard(CODES.MALFORMED, 'hours must be a finite number'));
      } else if (cmd.hours < 0) {
        // Hard, not soft: rewinding is done by replaying a prefix of the log, not by
        // running the clock backwards. A negative advance would leave events stamped
        // after the clock they happened at.
        v.push(hard(CODES.TIME_REVERSED, 'the campaign clock does not run backwards'));
      }
      break;

    case 'teleport_unit':
      requireUnit(cmd.unitId);
      if (cmd.column.length === 0) {
        v.push(hard(CODES.MALFORMED, 'a unit must be somewhere'));
      }
      requireOnMap(cmd.column, 'column hex');
      break;

    case 'reveal':
    case 'conceal':
      requireCommander(cmd.commanderId);
      requireOnMap(cmd.coords, 'hex');
      break;

    case 'declare_battle':
    case 'end_battle':
      if (cmd.coords.length === 0) {
        v.push(hard(CODES.MALFORMED, 'a battle has to be somewhere'));
      }
      requireOnMap(cmd.coords, 'hex');
      if (cmd.kind === 'declare_battle') {
        // Forces that cannot cross to each other cannot engage: across a major river
        // with no bridge or ford, or white water, they observe and nothing more. Soft —
        // a referee with a boat bridge in mind, or two fights to declare at once, says so.
        const across = riverBetween(world, cmd.coords.filter((c) => onMap(world, c)));
        if (across.length > 0) {
          const [a, b] = across[0]!;
          v.push(
            soft(
              CODES.RIVER_BETWEEN_FORCES,
              `a river nobody can cross runs between ${key(a)} and ${key(b)}; forces ` +
                'either side of it can observe each other but not engage',
            ),
          );
        }
      }
      break;

    case 'set_daylight':
      for (const m of daylightProblems(cmd)) v.push(hard(CODES.MALFORMED, m));
      break;

    case 'set_standing_orders':
      requireUnit(cmd.unitId);
      if (cmd.orders !== null) {
        for (const m of standingOrdersProblems(cmd.orders, cfg)) v.push(hard(CODES.MALFORMED, m));
      }
      break;

    case 'set_discipline': {
      requireUnit(cmd.unitId);
      const kind = cfg.supplyKinds[cmd.supply];
      if (kind === undefined || !Object.hasOwn(cfg.supplyKinds, cmd.supply)) {
        v.push(hard(CODES.MALFORMED, `${cmd.supply} is not a kind of supply this campaign uses`));
      } else if (!Object.hasOwn(kind.disciplines, cmd.level)) {
        v.push(
          hard(
            CODES.MALFORMED,
            `${cmd.level} is not a level of ${cmd.supply}: ${Object.keys(kind.disciplines).join(', ')}`,
          ),
        );
      } else if (kind.disciplines[cmd.level]!.forcedOnly) {
        // Soft: hunger puts a division on it, and a referee may. Nobody orders it.
        v.push(soft(CODES.FORCED_ONLY, `no commander puts their troops on ${cmd.level}`));
      }
      break;
    }

    case 'post_garrison': {
      const u = requireUnit(cmd.unitId);
      if (u === undefined) break;
      const head = u.column[0];
      if (head === undefined || hexAt(world, head)?.settlementName == null) {
        v.push(hard(CODES.MALFORMED, `${u.name} is not standing in a town or village`));
      } else if (state.postings.has(u.id)) {
        v.push(hard(CODES.MALFORMED, `${u.name} is already a garrison`));
      } else if (state.tasks.get(u.id)?.complete === false) {
        // Posted on its way through, it would be the garrison of a town it is leaving.
        v.push(hard(CODES.MALFORMED, `${u.name} is marching; halt it before posting it`));
      } else if (!isDivision(u)) {
        v.push(soft(CODES.NOT_A_DIVISION, `only a division can be a garrison; anything smaller is a picket`));
      }
      break;
    }

    case 'recall_garrison':
      requireUnit(cmd.unitId);
      if (!state.postings.has(cmd.unitId)) {
        v.push(hard(CODES.MALFORMED, `${cmd.unitId} is not a garrison`));
      }
      break;

    case 'record_combat':
      requireUnit(cmd.unitId);
      if (!Number.isFinite(cmd.hours) || cmd.hours <= 0 || cmd.hours > 24) {
        v.push(hard(CODES.MALFORMED, 'hours of fighting must be more than 0 and at most 24'));
      }
      break;

    case 'set_unit_stats': {
      const u = requireUnit(cmd.unitId);
      const problems = unitStatProblems(cmd.changes);
      for (const m of problems) v.push(hard(CODES.MALFORMED, m));
      const named =
        problems.length > 0
          ? []
          : [...Object.keys(cmd.changes.supplies ?? {}), ...Object.keys(cmd.changes.supplyCaps ?? {})];
      for (const id of named) {
        if (!Object.hasOwn(cfg.supplyKinds, id)) {
          v.push(hard(CODES.MALFORMED, `${id} is not a kind of supply this campaign uses`));
        }
      }
      const change = problems.length === 0 ? cmd.changes.formationChange : undefined;
      if (u !== undefined && change != null) {
        // Hard: a change that finished in the past would complete on the next hour as if
        // it had just happened, and one to what the unit already is completes into nothing.
        if (change.completesAtHours < state.clockHours) {
          v.push(hard(CODES.MALFORMED, 'a change of formation finishes now or later, not before'));
        }
        if (change.to === (cmd.changes.formation ?? u.formation)) {
          v.push(hard(CODES.MALFORMED, `${u.name} would be changing into what it already is`));
        }
      }
      break;
    }

    case 'reassign_patrol': {
      const patrol = requireUnit(cmd.unitId);
      const parent = requireUnit(cmd.parentUnitId);
      if (patrol !== undefined && !isPatrol(patrol)) {
        v.push(hard(CODES.MALFORMED, `${patrol.name} is a formation, not a patrol`));
      }
      if (parent !== undefined && isPatrol(parent)) {
        v.push(hard(CODES.MALFORMED, `a patrol answers to a formation, and ${parent.name} is a patrol`));
      }
      if (patrol !== undefined && parent !== undefined && patrol.faction !== parent.faction) {
        v.push(hard(CODES.WRONG_FACTION, `${patrol.name} cannot answer to the other side`));
      }
      break;
    }

    case 'send_despatch': {
      const from = requireCommander(cmd.from);
      const to = requireCommander(cmd.to);
      requireOnMap(cmd.via ?? [], 'waypoint');

      const empty =
        (cmd.body.text ?? '').trim() === '' &&
        (cmd.body.contacts ?? []).length === 0 &&
        cmd.body.unitReport === undefined;
      if (empty) {
        v.push(hard(CODES.MALFORMED, 'a despatch with nothing written on it is not a despatch'));
      }

      if (from !== undefined && to !== undefined) {
        // Hard, both. Writing to the other side is not a despatch: if it ever becomes a
        // mechanic — a summons to surrender, a parley — it will be a different one with
        // its own rules. And a despatch to somebody two links away and out of sight is
        // one no rider is sent with; it goes to the officer in between.
        if (from.faction !== to.faction || cmd.from === cmd.to) {
          v.push(hard(CODES.WRONG_FACTION, `${cmd.from} cannot write to ${cmd.to}`));
        } else if (!mayWriteTo(state, world, cfg, cmd.from, cmd.to)) {
          v.push(
            hard(
              CODES.OUT_OF_REACH,
              `${to.name} is neither ${from.name}'s direct superior, nor a direct ` +
                `subordinate, nor in sight`,
            ),
          );
        }

        const fromUnit = state.units.get(from.unitId);
        const toUnit = state.units.get(to.unitId);
        const origin = fromUnit?.column[0];
        const destination = toUnit?.column[0];

        if (origin === undefined || destination === undefined) {
          v.push(hard(CODES.NO_SUCH_UNIT, 'a despatch needs a formation at both ends'));
        } else if (planRide(world, cfg, origin, destination, cmd.via ?? []) === null) {
          v.push(
            soft(
              CODES.NO_COURIER_ROUTE,
              `no rider can get from ${key(origin)} to ${key(destination)} that way`,
            ),
          );
        }
      }
      break;
    }

    case 'write_to_referee': {
      const from = requireCommander(cmd.from);
      if (cmd.text.trim() === '') {
        v.push(hard(CODES.MALFORMED, 'a note with nothing written on it is not a note'));
      }
      if (from !== undefined && !state.units.has(from.unitId)) {
        // Every decision names a formation, and this one names theirs.
        v.push(hard(CODES.NO_SUCH_UNIT, `${from.name} has no formation to write from`));
      }
      break;
    }

    case 'set_task': {
      const unit = requireUnit(cmd.unitId);
      requireOnMap([cmd.destination, ...(cmd.via ?? [])], 'destination');
      if (unit !== undefined && onMap(world, cmd.destination)) {
        // Soft, and checked against the real ground: a referee ordering a march to the
        // far bank of an unbridged river should be told, and should still be able to
        // order it — the column will discover the problem where it stands, which is the
        // point.
        const via = cmd.via ?? [];
        if (planMarch(world, cfg, unit, cmd.destination, undefined, via) === null) {
          // Naming the waypoint matters: "cannot reach Quatre Bras" sends a referee
          // looking at the destination when the ground they cannot cross is two legs back.
          const legs = [...via, cmd.destination];
          const blocked = legs.find(
            (leg, i) => planMarch(world, cfg, unit, leg, undefined, legs.slice(0, i)) === null,
          );
          v.push(
            soft(
              CODES.NO_MARCH_ROUTE,
              `${cmd.unitId} cannot reach ${key(blocked ?? cmd.destination)} by any route`,
            ),
          );
        }
      }
      break;
    }

    case 'set_formation': {
      const unit = requireUnit(cmd.unitId);
      if (unit !== undefined && unit.formation === 'rout' && cmd.formation !== 'rout') {
        // Soft: a broken formation is not re-formed by an order, it is rallied, and what
        // that costs is the referee's to adjudicate. They may still insist.
        v.push(
          soft(
            CODES.NOT_IN_COMMAND,
            `${cmd.unitId} is routing and cannot simply be told to form up`,
          ),
        );
      }
      break;
    }

    case 'detach_patrol': {
      const unit = requireUnit(cmd.unitId);
      if (cmd.patrolId !== undefined && state.units.has(cmd.patrolId)) {
        v.push(hard(CODES.DUPLICATE_ID, `unit ${cmd.patrolId} already exists`));
      }
      if (cmd.at !== undefined) requireOnMap([cmd.at], 'patrol start');
      if (unit === undefined) break;

      // Soft, both of them. The rules give patrols to formations with Scout and let a
      // fourth be bought with troops; a referee running a scenario where a line division
      // pushes out vedettes should be able to say so, and be told what it costs.
      if (!hasTrait(unit, 'scout')) {
        v.push(
          soft(
            CODES.NOT_IN_COMMAND,
            `${cmd.unitId} has no Scout and cannot field patrols as of right`,
          ),
        );
      }
      const out = patrolsOf(state, cmd.unitId).length;
      if (out >= cfg.freePatrols) {
        v.push(
          soft(
            CODES.UNIT_TOO_SMALL,
            `${cmd.unitId} already has ${out} patrols out; a further one costs ` +
              `${cfg.extraPatrolCost} paperStrength permanently`,
          ),
        );
      }
      break;
    }

    case 'clear_task':
      requireUnit(cmd.unitId);
      break;

    case 'resolve_decision': {
      const decision = state.decisions.get(cmd.decisionId);
      if (decision === undefined) {
        v.push(hard(CODES.NO_SUCH_DECISION, `there is no decision ${cmd.decisionId}`));
        break;
      }
      if (cmd.favouring !== undefined) {
        // Hard, and checked against the decision rather than against the order of battle:
        // giving the hex to a formation that was not contesting it would produce a ruling
        // the scheduler cannot act on.
        const contesting = [decision.unitId, ...contestants(decision)];
        if (!contesting.includes(cmd.favouring)) {
          v.push(
            hard(
              CODES.MALFORMED,
              `${cmd.favouring} is not contesting the hex in decision ${cmd.decisionId}`,
            ),
          );
        }
      }
      break;
    }
  }

  return v;
}

/**
 * What a command does, as events.
 *
 * Pure given `rng`. Called only after `check` has been consulted, so it may assume the
 * command is coherent — but not that it is legal, since a forced command reaches here
 * with its soft violations intact.
 */
export function decide( // eslint-disable-line complexity
  cmd: Command,
  state: CampaignState,
  world: World,
  rng: Rng,
  cfg: CampaignConfig = DEFAULT_CONFIG,
): EventPayload[] {
  switch (cmd.kind) {
    case 'create_campaign':
      return [
        {
          kind: 'campaign_created',
          world: cmd.world,
          seed: cmd.seed,
          name: cmd.name,
          startHours: cmd.startHours ?? 0,
        },
      ];

    case 'add_faction':
      return [{ kind: 'faction_added', faction: cmd.faction }];

    case 'add_commander':
      return [{ kind: 'commander_added', commander: cmd.commander }];

    case 'remove_commander':
      return [{ kind: 'commander_removed', commanderId: cmd.commanderId }];

    case 'reassign_commander':
      return [
        {
          kind: 'commander_reassigned',
          commanderId: cmd.commanderId,
          ...(cmd.unitId !== undefined ? { unitId: cmd.unitId } : {}),
          ...(cmd.superiorId !== undefined ? { superiorId: cmd.superiorId } : {}),
        },
      ];

    case 'rename_commander':
      return [{ kind: 'commander_renamed', commanderId: cmd.commanderId, name: cmd.name.trim() }];

    case 'add_unit':
      return [{ kind: 'unit_added', unit: cmd.unit }];

    case 'remove_unit':
      return [{ kind: 'unit_removed', unitId: cmd.unitId }];

    case 'advance_clock':
      // Not a single event any more. Advancing the clock is the campaign happening:
      // columns march, riders ride, and the whole of it comes back as the facts it
      // produced, in the order it produced them.
      return [
        ...advance(state, world, cfg, rng, {
          hours: cmd.hours,
          ...(cmd.untilDecision !== undefined ? { untilDecision: cmd.untilDecision } : {}),
        }).payloads,
      ];

    case 'send_despatch':
      return [
        ...despatchNow(state, world, cfg, rng, {
          from: cmd.from,
          to: cmd.to,
          body: cmd.body,
          ...(cmd.via !== undefined ? { via: cmd.via } : {}),
          ...(cmd.forwardedFrom !== undefined ? { forwardedFrom: cmd.forwardedFrom } : {}),
        }),
      ];

    case 'set_task': {
      const unit = state.units.get(cmd.unitId);
      const via = cmd.via ?? [];
      const path =
        unit === undefined ? null : planMarch(world, cfg, unit, cmd.destination, undefined, via);
      const next = path?.[1];

      const task: Task = {
        unitId: cmd.unitId,
        destination: cmd.destination,
        via,
        setAtHours: state.clockHours,
        fromDespatchId: cmd.fromDespatchId ?? null,
        nextHex: next ?? null,
        // Nothing walked yet. The first hour of movement the scheduler hands out is what
        // starts the column moving; a task is an order, not a head start.
        progressHours: 0,
        // A march to where the column already stands is over before it starts, which is
        // a legitimate thing for a referee to order and should not leave a task running.
        // Waypoints on other ground are not: there the column has somewhere to go even
        // though it is standing on its destination, and `next` will have found it.
        complete: next === undefined,
        viaIndex: 0,
      };
      // Marching a garrison out ends its posting, written down so the log says so.
      return [
        ...(state.postings.has(cmd.unitId)
          ? [{ kind: 'garrison_recalled' as const, unitId: cmd.unitId }]
          : []),
        { kind: 'task_set', task },
      ];
    }

    case 'set_formation': {
      const unit = state.units.get(cmd.unitId);
      if (unit === undefined) return [];

      const hours = cfg.formationChangeHours[unit.formation][cmd.formation];
      // Already there, or already on the way there. A second click on "occupy" is the
      // referee saying the same thing twice, not a fresh order — and restarting the
      // change would charge the twenty-four hours again from the present hour, so a
      // formation could be kept changing forever by a commander who kept asking.
      const already =
        unit.formationChange == null
          ? unit.formation === cmd.formation
          : unit.formationChange.to === cmd.formation;
      if (already) return [];

      const out: EventPayload[] = [];
      // A march is a thing a formation does in column of march. Told to make camp, form
      // for battle or occupy a town, it is no longer doing that — so the order is called
      // off rather than left standing to restart the moment the change completes.
      if (cmd.formation !== 'march' && state.tasks.get(cmd.unitId)?.complete === false) {
        out.push({ kind: 'task_cleared', unitId: cmd.unitId });
      }

      out.push(
        hours <= 0
          ? { kind: 'formation_changed', unitId: cmd.unitId, to: cmd.formation, atHours: state.clockHours }
          : {
              kind: 'formation_change_began',
              unitId: cmd.unitId,
              from: unit.formation,
              to: cmd.formation,
              atHours: state.clockHours,
              completesAtHours: state.clockHours + hours,
              reason: 'ordered',
            },
      );
      return out;
    }

    case 'detach_patrol': {
      const parent = state.units.get(cmd.unitId);
      const at = cmd.at ?? parent?.column[0];
      if (parent === undefined || at === undefined) return [];

      const out = patrolsOf(state, cmd.unitId).length;
      // Free until the rules' allowance is spent, and then paid for out of the rolls —
      // permanently, because the troops do not come back when the patrol does.
      const costPaperStrength = out >= cfg.freePatrols ? cfg.extraPatrolCost : 0;

      // The first free number rather than the count. A patrol that has been destroyed or
      // recalled leaves a gap, and numbering from the ones still out would hand the next
      // detachment an identifier a live patrol is already using — which `check` does not
      // catch, because it only guards ids the caller named, and which `reduce` would
      // then silently overwrite.
      let nth = out + 1;
      while (state.units.has(`${cmd.unitId}-p${nth}`)) nth += 1;

      const id = cmd.patrolId ?? `${cmd.unitId}-p${nth}`;
      const defaults = cfg.kindDefaults.cavalry;

      const patrol: Unit = {
        id,
        name: cmd.name ?? `${parent.name} patrol ${nth}`,
        faction: parent.faction,
        // Cavalry, because the rules move a patrol as cavalry — it is a handful of
        // troopers however the division it came from marches.
        kind: 'cavalry',
        paperStrength: cfg.patrolPaperStrength,
        // Zero, and meaning "not tracked" rather than "none left". A patrol is not a
        // formation in miniature: twenty troopers do not hold a line, do not run out of
        // food on a two-day ride, and are not worn down by a fatigue table written for a
        // division. `isBroken` and `emptySupplies` read the parentage before the number,
        // so nothing takes these zeroes for a crisis.
        fatigue: 0,
        experience: parent.experience,
        morale: 0,
        supplies: {},
        supplyCaps: {},
        disciplines: {},
        guns: 0,
        marchSpeedKmh: defaults.marchSpeedKmh,
        spacingM: defaults.spacingM,
        spacingMultiplier: 1,
        // Scout travels with them: a patrol is the parent's eyes, detached.
        traits: ['scout'],
        formation: 'march',
        formationChange: null,
        column: [at],
        hoursMarchedToday: 0,
        corps: parent.corps,
        parentUnitId: parent.id,
      };

      return [{ kind: 'patrol_detached', patrol, parentUnitId: parent.id, costPaperStrength }];
    }

    case 'clear_task':
      return [{ kind: 'task_cleared', unitId: cmd.unitId }];

    case 'write_to_referee': {
      const from = state.commanders.get(cmd.from)!;
      return [
        {
          kind: 'decision_raised',
          decision: {
            // The id its event will take, as the scheduler mints them.
            id: `k${state.nextSeq}`,
            commanderId: cmd.from,
            unitId: from.unitId,
            atHours: state.clockHours,
            trigger: 'referee_note',
            context: { text: cmd.text.trim() },
            resolvedAtHours: null,
            note: null,
            favouring: null,
          },
        },
      ];
    }

    case 'resolve_decision':
      return [
        {
          kind: 'decision_resolved',
          decisionId: cmd.decisionId,
          atHours: state.clockHours,
          note: cmd.note ?? null,
          favouring: cmd.favouring ?? null,
        },
      ];

    case 'reassign_patrol':
      return [{ kind: 'patrol_reassigned', unitId: cmd.unitId, parentUnitId: cmd.parentUnitId }];

    case 'teleport_unit': {
      // Put somewhere else by hand, a garrison has left its town, and the log says so.
      const posted = state.postings.get(cmd.unitId);
      const head = cmd.column[0];
      const left = posted !== undefined && (head === undefined || key(head) !== posted);
      return [
        ...(left ? [{ kind: 'garrison_recalled' as const, unitId: cmd.unitId }] : []),
        { kind: 'unit_teleported', unitId: cmd.unitId, column: cmd.column },
      ];
    }

    case 'reveal':
      return [{ kind: 'hexes_surveyed', commanderId: cmd.commanderId, coords: cmd.coords }];

    case 'conceal':
      return [{ kind: 'hexes_forgotten', commanderId: cmd.commanderId, coords: cmd.coords }];

    case 'set_unit_stats': {
      // The hours on the road arrive as one number and are kept as the unit keeps them, by
      // the hour, so the log replays to the same cap without knowing the clock it was set at.
      // The hours since a rest carry the hour they were set at, so a rest is counted from
      // then rather than from a march that ended before the referee spoke.
      const { roadHoursLast24, ...rest } = unitStatChangesOf(cmd.changes);
      const changes: UnitStatSet = {
        ...rest,
        ...(roadHoursLast24 === undefined
          ? {}
          : { roadHours: roadHoursEnding(roadHoursLast24, state.clockHours) }),
        ...(rest.hoursMarchedToday === undefined ? {} : { restFromHours: state.clockHours }),
        // A formation set by hand is what the unit is now, so a change it was part-way
        // through must not finish on the hour and undo it — unless the referee set the
        // change too. Written into the event, so the log says so and replays as it was.
        ...(rest.formation !== undefined && rest.formationChange === undefined
          ? { formationChange: null }
          : {}),
      };
      return [{ kind: 'unit_stat_set', unitId: cmd.unitId, changes }];
    }

    case 'declare_battle':
      return [{ kind: 'battle_declared', coords: cmd.coords }];

    case 'end_battle':
      return [{ kind: 'battle_ended', coords: cmd.coords }];

    case 'set_daylight':
      return [
        { kind: 'daylight_set', sunriseHour: cmd.sunriseHour, sunsetHour: cmd.sunsetHour },
      ];

    case 'set_discipline': {
      const kind = cfg.supplyKinds[cmd.supply]!;
      const unitIds =
        cmd.cascade === false ? [cmd.unitId] : cascadeOf(state, cfg, cmd.unitId);
      return [
        {
          kind: 'discipline_set',
          supply: cmd.supply,
          // The kind's own default is written as null: the unit then follows the kind.
          level: cmd.level === kind.defaultDiscipline ? null : cmd.level,
          unitIds,
        },
      ];
    }

    case 'post_garrison':
      return [
        { kind: 'garrison_posted', unitId: cmd.unitId, hex: key(state.units.get(cmd.unitId)!.column[0]!) },
      ];

    case 'recall_garrison':
      return [{ kind: 'garrison_recalled', unitId: cmd.unitId }];

    case 'record_combat': {
      const unit = state.units.get(cmd.unitId)!;
      return [
        {
          kind: 'combat_fought',
          unitId: cmd.unitId,
          hours: cmd.hours,
          used: combatUse(cfg.supplyKinds, unit, cmd.hours),
          fatigue: cmd.hours * cfg.combatFatiguePerHour,
        },
      ];
    }

    case 'set_standing_orders':
      return [
        {
          kind: 'standing_orders_set',
          unitId: cmd.unitId,
          orders: cmd.orders === null ? null : standingOrdersOf(cmd.orders),
        },
      ];
  }
}

/**
 * Check, then act. Nothing is written when the checks refuse.
 *
 * `opts.strictness` overrides the campaign's setting for this one command, which is what
 * lets a referee be permissive once without loosening the whole session.
 */
export function apply(
  cmd: Command,
  state: CampaignState,
  world: World,
  strictness: Strictness,
  opts: ApplyOptions = {},
): Outcome {
  const effective = opts.strictness ?? strictness;
  const forced = opts.force ?? false;
  const actor = opts.actor ?? REFEREE;

  // With the referee's daylight laid over it, so every rule that asks when the sun sets
  // hears the answer they gave rather than the one the campaign was created with.
  const cfg = configAt(opts.cfg ?? DEFAULT_CONFIG, state);

  const violations = check(cmd, state, world, cfg);
  if (refuses(violations, effective, forced)) {
    return { ok: false, state, events: [], violations };
  }

  const bent = bypassed(violations, effective, forced);
  const rng = rngFor(state.seed, state.nextSeq);
  const payloads = decide(cmd, state, world, rng, cfg);

  let next = state;
  const events: LoggedEvent[] = [];
  for (const payload of payloads) {
    const event: LoggedEvent = {
      seq: next.nextSeq,
      // Stamped from the state as it stands, so an event that advances the clock is
      // logged at the hour it happened rather than the hour it produced.
      clockHours: next.clockHours,
      actor,
      payload,
      forced,
      strictness: effective,
      // Only the first event of a command carries the audit; the rest are consequences
      // of a decision already recorded, and repeating it would overstate what was bent.
      bypassed: events.length === 0 ? bent : [],
    };
    events.push(event);
    next = reduce(next, event);
  }

  return { ok: true, state: next, events, violations };
}

/** `apply`, but a refusal throws. Convenient in scenario setup and in tests. */
export function applyOrThrow(
  cmd: Command,
  state: CampaignState,
  world: World,
  strictness: Strictness,
  opts: ApplyOptions = {},
): Outcome {
  const outcome = apply(cmd, state, world, strictness, opts);
  if (!outcome.ok) throw new RuleViolation(outcome.violations);
  return outcome;
}

/** Run a sequence of commands, stopping at the first refusal. */
export function applyAll(
  cmds: readonly Command[],
  state: CampaignState,
  world: World,
  strictness: Strictness,
  opts: ApplyOptions = {},
): Outcome {
  let s = state;
  const events: LoggedEvent[] = [];
  for (const cmd of cmds) {
    const outcome = apply(cmd, s, world, strictness, opts);
    events.push(...outcome.events);
    s = outcome.state;
    if (!outcome.ok) return { ok: false, state: s, events, violations: outcome.violations };
  }
  return { ok: true, state: s, events, violations: [] };
}

export { EMPTY_STATE, byCommander, REFEREE };
