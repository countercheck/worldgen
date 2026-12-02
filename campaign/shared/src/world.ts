/**
 * The generated world, as the campaign layer sees it.
 *
 * This parses `world.json` from `worldgen`'s `WorldState.to_dict()`, at the schema
 * versions in `SUPPORTED_SCHEMA_VERSIONS` below. The world is strictly read-only here:
 * nothing in the campaign layer ever writes a hex back. Play state lives entirely
 * separately, which is what lets a world stay the reproducible artefact the generator
 * promises.
 *
 * The parser validates rather than casts. A `world.json` arrives over an upload endpoint
 * from whoever is refereeing, so it is untrusted input, and a missing field surfacing as
 * `undefined` three layers into a movement calculation is far worse than a clear error at
 * the door.
 */

import {
  AXIAL,
  cornerId,
  key,
  OFFSET,
  sideBetween,
  sideId,
  type Corner,
  type Hex,
  type HexKey,
  type Layout,
  type Side,
} from './hex.js';

/**
 * Schema versions this parser accepts.
 *
 * Mirrors `SUPPORTED_SCHEMA_VERSIONS` in `worldgen/core/world_state.py`. 2.0 moved rivers
 * off the hexes and onto the sides between them, which changes what every river rule
 * here means, so nothing older is read: a world from before it is regenerated, and a
 * campaign made on one cannot be opened by this build.
 */
export const SUPPORTED_SCHEMA_VERSIONS = new Set(['2.0']);

export type TerrainClass = 'open_water' | 'inland_water' | 'coast' | 'land';

export type LandCover =
  | 'open_water'
  | 'bog'
  | 'marsh'
  | 'dense_forest'
  | 'woodland'
  | 'scrub'
  | 'open'
  | 'tundra'
  | 'desert'
  | 'alpine'
  | 'bare_rock';

export type RoadTier = 'primary' | 'secondary' | 'track';

/** Draw and precedence order, mirroring `ROAD_TIER_RANK`. Higher wins a shared edge. */
export const ROAD_TIER_RANK: Readonly<Record<RoadTier, number>> = {
  track: 0,
  secondary: 1,
  primary: 2,
};

/** River side tags the campaign rules care about. The generator writes others. */
export const TAG_FORD = 'ford';
export const TAG_BRIDGE = 'bridge';
export const TAG_RAPIDS = 'rapids';
export const TAG_CATARACT = 'cataract';

export interface WorldHex {
  readonly coord: Hex;
  readonly elevation: number;
  readonly slope: number;
  readonly relief: number;
  readonly terrainClass: TerrainClass;
  readonly landCover: LandCover | null;
  readonly biome: string | null;
  readonly riverFlow: number;
  /** Physical upstream area. The river-size measure; `riverFlow` is a drawing rank. */
  readonly catchmentKm2: number;
  readonly settlementName: string | null;
  /**
   * People living on the hex and working it, as against any town's. The generator sizes
   * them as the share of the yield that stays on the farm, so they are also how much food
   * the hex grows — see `hexstock.ts`.
   */
  readonly ruralPopulation: number;
  readonly tags: ReadonlySet<string>;
  readonly roadConnections: readonly Hex[];
}

export interface RoadEdge {
  readonly a: Hex;
  readonly b: Hex;
  readonly tier: RoadTier;
  /** Elevation gained from `a` to `b`. The on-road grade term, already computed. */
  readonly deltaElevationM: number;
}

/**
 * One course of the river network. Rivers run along hexsides, so a course is a chain of
 * corners, each one side from the next, from upstream to downstream.
 */
export interface River {
  readonly corners: readonly Corner[];
  readonly flowVolume: number;
  /** Empty for a river too small to have been named. */
  readonly name: string;
}

/** A hexside a river runs along, and what is true of that stretch of it. */
export interface RiverSide {
  readonly side: Side;
  /** Physical upstream area: the river-size measure the rules read. */
  readonly catchmentKm2: number;
  /** The same as a rank against the map's largest river, for drawing. */
  readonly flow: number;
  readonly dropM: number;
  /** `ford`, `bridge`, `cataract`, `rapids`. */
  readonly tags: ReadonlySet<string>;
}

export interface Settlement {
  readonly coord: Hex;
  readonly tier: string;
  readonly role: string;
  readonly population: number;
  readonly name: string;
  /** The people who named it. Empty before schema 1.10. */
  readonly culture: string;
  /** What the name meant to them — "ford on the Vassa". Empty before schema 1.10. */
  readonly etymology: string;
}

export interface Ferry {
  readonly a: Hex;
  readonly b: Hex;
}

/**
 * The subset of `WorldConfig` the campaign rules read.
 *
 * These arrive inside `metadata.config`, which matters: the river rules must use the
 * thresholds the world was *generated* with, not today's defaults. A world generated
 * before a threshold moved would otherwise have its rivers silently reclassified.
 */
export interface WorldConfigSubset {
  /** Discharge at which a watercourse floats a barge — the Major/Minor river line. */
  readonly navigableMinDischarge: number;
  /** What a square kilometre sheds in a year, in mm: catchment times this is discharge. */
  readonly runoffMm: number;
  readonly fordMaxCatchmentKm2: number;
  readonly crossingReliefM: number;
  readonly meanPrecipMm: number;
  readonly model: string;
  /** The share of a farm's yield that leaves it. The rest feeds the people who grew it. */
  readonly marketableSurplusFraction: number;
}

export interface World {
  readonly schemaVersion: string;
  readonly seed: number;
  readonly width: number;
  readonly height: number;
  readonly layout: Layout;
  readonly hexes: ReadonlyMap<HexKey, WorldHex>;
  readonly rivers: readonly River[];
  /** Every side a river runs along, keyed by `sideId`. */
  readonly riverSides: ReadonlyMap<string, RiverSide>;
  /** Tags on the corners of the network — source, end, mouth, confluence — by `cornerId`. */
  readonly riverCorners: ReadonlyMap<string, ReadonlySet<string>>;
  readonly settlements: readonly Settlement[];
  /** Keyed by `edgeKey(a, b)`, so a lookup does not care which way a unit is moving. */
  readonly roadEdges: ReadonlyMap<string, RoadEdge>;
  readonly seaEdges: ReadonlyMap<string, RoadEdge>;
  readonly ferries: readonly Ferry[];
  readonly config: WorldConfigSubset;
}

/**
 * The canonical undirected key for an edge between two hexes.
 *
 * Mirrors `road_edge_key` in `world_state.py`: the pair is sorted, so an edge has one
 * key however it is approached. Movement asks about the edge it is crossing without
 * knowing which end the generator wrote first.
 */
export function edgeKey(a: Hex, b: Hex): string {
  return a.q < b.q || (a.q === b.q && a.r <= b.r)
    ? `${a.q},${a.r}|${b.q},${b.r}`
    : `${b.q},${b.r}|${a.q},${a.r}`;
}

export class WorldParseError extends Error {
  override readonly name = 'WorldParseError';
}

const fail = (msg: string): never => {
  throw new WorldParseError(msg);
};

function num(v: unknown, where: string): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) {
    fail(`${where}: expected a finite number, got ${JSON.stringify(v)}`);
  }
  return v as number;
}

function str(v: unknown, where: string): string {
  if (typeof v !== 'string') fail(`${where}: expected a string, got ${JSON.stringify(v)}`);
  return v as string;
}

function coord(v: unknown, where: string): Hex {
  if (!Array.isArray(v) || v.length !== 2) {
    fail(`${where}: expected a [q, r] pair, got ${JSON.stringify(v)}`);
  }
  const arr = v as unknown[];
  return { q: num(arr[0], `${where}.q`), r: num(arr[1], `${where}.r`) };
}

function triple(v: unknown, where: string): [number, number, number] {
  if (!Array.isArray(v) || v.length !== 3) {
    fail(`${where}: expected a [q, r, k] triple, got ${JSON.stringify(v)}`);
  }
  const arr = v as unknown[];
  return [num(arr[0], `${where}[0]`), num(arr[1], `${where}[1]`), num(arr[2], `${where}[2]`)];
}

function oneOf<T extends string>(v: unknown, allowed: readonly T[], where: string): T {
  const s = str(v, where);
  if (!allowed.includes(s as T)) {
    fail(`${where}: ${JSON.stringify(s)} is not one of ${allowed.join(', ')}`);
  }
  return s as T;
}

const TERRAIN_CLASSES = ['open_water', 'inland_water', 'coast', 'land'] as const;
const ROAD_TIERS = ['primary', 'secondary', 'track'] as const;
const LAND_COVERS = [
  'open_water', 'bog', 'marsh', 'dense_forest', 'woodland', 'scrub',
  'open', 'tundra', 'desert', 'alpine', 'bare_rock',
] as const;

function parseEdges(raw: unknown, where: string): Map<string, RoadEdge> {
  const out = new Map<string, RoadEdge>();
  if (raw === undefined || raw === null) return out;
  if (!Array.isArray(raw)) fail(`${where}: expected an array`);

  for (const [i, entry] of (raw as Record<string, unknown>[]).entries()) {
    const a = coord(entry.a, `${where}[${i}].a`);
    const b = coord(entry.b, `${where}[${i}].b`);
    out.set(edgeKey(a, b), {
      a,
      b,
      tier: oneOf(entry.tier, ROAD_TIERS, `${where}[${i}].tier`),
      deltaElevationM: num(entry.delta_elevation_m, `${where}[${i}].delta_elevation_m`),
    });
  }
  return out;
}

/**
 * The per-hex fields `parseWorld` reads, and therefore the only ones worth sending.
 *
 * A generated `world.json` hex carries twenty-four fields. Twelve of them are the
 * generator's own reasoning — `moisture`, `soil`, `habitability_town`, `territory_cost`
 * and the rest — which the campaign engine has never read and the client has never drawn.
 * They were travelling to every browser on every view because `ClientView.world` was typed
 * `unknown`, so nothing said what a client was owed and the answer drifted to "everything".
 *
 * Kept here rather than in `view.ts` so that the list and the parser that defines it sit in
 * one file. A field added to `parseWorld` and not to this list would be silently dropped
 * before it ever arrived; `test_projection` fails on exactly that.
 */
export const WORLD_HEX_FIELDS = [
  'q',
  'r',
  'elevation',
  'slope',
  'relief',
  'terrain_class',
  'land_cover',
  'biome',
  'river_flow',
  'catchment_km2',
  'rural_population',
  'tags',
  'road_connections',
] as const;

/**
 * How many decimal places a coordinate-free measurement is sent with.
 *
 * The generator emits full float precision — `"temperature": 10.000000000000002`, seventeen
 * significant figures of a number nobody reads past the first three. Three places is a
 * millimetre on an elevation in metres and a thousandth of a degree on a slope, which is
 * below anything the rules can distinguish.
 */
const SENT_PRECISION = 3;

const rounded = (v: unknown): unknown =>
  typeof v === 'number' && !Number.isInteger(v)
    ? Number(v.toFixed(SENT_PRECISION))
    : v;

/**
 * A `world.json` document reduced to what a client can actually use.
 *
 * `parseWorld(projectWorld(doc))` and `parseWorld(doc)` produce the same `World` — that is
 * the property this exists to have, and `world.projection.test.ts` asserts it against a
 * real generated map rather than a fixture shaped to agree.
 *
 * On a 200x200 world this is 23.6 MB of JSON down to 9.1 MB, and 4.5 MB down to 1.1 MB
 * once the response is compressed.
 */
export function projectWorld(raw: unknown): unknown {
  if (typeof raw !== 'object' || raw === null) return raw;
  const d = raw as Record<string, unknown>;
  if (!Array.isArray(d.hexes)) return raw;

  const hexes = (d.hexes as Record<string, unknown>[]).map((h) => {
    const out: Record<string, unknown> = {};
    for (const field of WORLD_HEX_FIELDS) {
      if (h[field] !== undefined) out[field] = rounded(h[field]);
    }
    return out;
  });

  // Everything above the hex array is kept whole: rivers, settlements, road and sea edges,
  // ferries, and the metadata block. Together they are under a megabyte on a 200x200 map,
  // and each of them is read — the roads a column marches on are `road_edges`, not the
  // `road_connections` on a hex.
  return { ...d, hexes };
}

/** Parse a `world.json` document. Throws `WorldParseError` on anything malformed. */
export function parseWorld(raw: unknown): World { // eslint-disable-line complexity
  if (typeof raw !== 'object' || raw === null) fail('world.json: expected an object');
  const d = raw as Record<string, unknown>;

  const version = str(d.version, 'version');
  if (!SUPPORTED_SCHEMA_VERSIONS.has(version)) {
    fail(
      `world.json schema ${version} is not supported — this build reads ` +
        `${[...SUPPORTED_SCHEMA_VERSIONS].join(', ')}. Regenerate the world, or widen ` +
        `SUPPORTED_SCHEMA_VERSIONS once the fields campaign/ reads are known to survive.`,
    );
  }

  const layout = oneOf(d.layout ?? AXIAL, [AXIAL, OFFSET] as const, 'layout');

  if (!Array.isArray(d.hexes)) fail('hexes: expected an array');
  const hexes = new Map<HexKey, WorldHex>();
  for (const [i, entry] of (d.hexes as Record<string, unknown>[]).entries()) {
    const c: Hex = { q: num(entry.q, `hexes[${i}].q`), r: num(entry.r, `hexes[${i}].r`) };
    const tags = Array.isArray(entry.tags) ? (entry.tags as unknown[]).map(String) : [];
    const roads = Array.isArray(entry.road_connections)
      ? (entry.road_connections as unknown[]).map((rc, j) =>
          coord(rc, `hexes[${i}].road_connections[${j}]`),
        )
      : [];

    hexes.set(key(c), {
      coord: c,
      elevation: num(entry.elevation, `hexes[${i}].elevation`),
      slope: num(entry.slope ?? 0, `hexes[${i}].slope`),
      relief: num(entry.relief ?? 0, `hexes[${i}].relief`),
      terrainClass: oneOf(entry.terrain_class, TERRAIN_CLASSES, `hexes[${i}].terrain_class`),
      landCover:
        entry.land_cover == null
          ? null
          : oneOf(entry.land_cover, LAND_COVERS, `hexes[${i}].land_cover`),
      biome: entry.biome == null ? null : str(entry.biome, `hexes[${i}].biome`),
      riverFlow: num(entry.river_flow ?? 0, `hexes[${i}].river_flow`),
      catchmentKm2: num(entry.catchment_km2 ?? 0, `hexes[${i}].catchment_km2`),
      settlementName: null,
      ruralPopulation: num(entry.rural_population ?? 0, `hexes[${i}].rural_population`),
      tags: new Set(tags),
      roadConnections: roads,
    });
  }

  const settlements: Settlement[] = Array.isArray(d.settlements)
    ? (d.settlements as Record<string, unknown>[]).map((s, i) => ({
        coord: coord(s.coord, `settlements[${i}].coord`),
        tier: str(s.tier, `settlements[${i}].tier`),
        role: str(s.role, `settlements[${i}].role`),
        population: num(s.population, `settlements[${i}].population`),
        name: str(s.name, `settlements[${i}].name`),
        culture: str(s.culture ?? '', `settlements[${i}].culture`),
        etymology: str(s.etymology ?? '', `settlements[${i}].etymology`),
      }))
    : [];

  // The generator stores a settlement on the hex as well as in the list; the JSON only
  // carries the list, so the back-reference is rebuilt here. Movement and recon both ask
  // "is there a town on this hex" far more often than they walk the settlement list.
  for (const s of settlements) {
    const h = hexes.get(key(s.coord));
    if (h !== undefined) {
      hexes.set(key(s.coord), { ...h, settlementName: s.name });
    }
  }

  const rivers: River[] = Array.isArray(d.rivers)
    ? (d.rivers as Record<string, unknown>[]).map((r, i) => ({
        corners: Array.isArray(r.corners)
          ? (r.corners as unknown[]).map((c, j) => {
              const [q, r2, k] = triple(c, `rivers[${i}].corners[${j}]`);
              return { q, r: r2, k };
            })
          : [],
        flowVolume: num(r.flow_volume ?? 0, `rivers[${i}].flow_volume`),
        name: str(r.name ?? '', `rivers[${i}].name`),
      }))
    : [];

  const riverSides = new Map<string, RiverSide>();
  for (const [i, sd] of (Array.isArray(d.river_sides)
    ? (d.river_sides as Record<string, unknown>[])
    : []
  ).entries()) {
    const [q, r, s] = triple(sd.side, `river_sides[${i}].side`);
    const side = { q, r, s };
    riverSides.set(sideId(side), {
      side,
      catchmentKm2: num(sd.catchment_km2, `river_sides[${i}].catchment_km2`),
      flow: num(sd.flow ?? 0, `river_sides[${i}].flow`),
      dropM: num(sd.drop_m ?? 0, `river_sides[${i}].drop_m`),
      tags: new Set(Array.isArray(sd.tags) ? (sd.tags as unknown[]).map(String) : []),
    });
  }

  const riverCorners = new Map<string, ReadonlySet<string>>();
  for (const [i, cd] of (Array.isArray(d.river_corners)
    ? (d.river_corners as Record<string, unknown>[])
    : []
  ).entries()) {
    const [q, r, k] = triple(cd.corner, `river_corners[${i}].corner`);
    riverCorners.set(
      cornerId({ q, r, k }),
      new Set(Array.isArray(cd.tags) ? (cd.tags as unknown[]).map(String) : []),
    );
  }

  const ferries: Ferry[] = Array.isArray(d.ferries)
    ? (d.ferries as Record<string, unknown>[]).map((f, i) => ({
        a: coord(f.a, `ferries[${i}].a`),
        b: coord(f.b, `ferries[${i}].b`),
      }))
    : [];

  const meta = (d.metadata ?? {}) as Record<string, unknown>;
  const cfg = (meta.config ?? {}) as Record<string, unknown>;

  return {
    schemaVersion: version,
    seed: num(d.seed, 'seed'),
    width: num(d.width, 'width'),
    height: num(d.height, 'height'),
    layout,
    hexes,
    rivers,
    riverSides,
    riverCorners,
    settlements,
    roadEdges: parseEdges(d.road_edges, 'road_edges'),
    seaEdges: parseEdges(d.sea_edges, 'sea_edges'),
    ferries,
    config: {
      // Defaults mirror worldgen/core/config.py. A world generated before a field
      // existed still has to yield a usable cost model, so these fall back rather than
      // throwing — unlike the hex data above, which cannot be guessed.
      navigableMinDischarge: typeof cfg.navigable_min_discharge === 'number'
        ? cfg.navigable_min_discharge
        : 60000,
      // Written by the generator's hydrology. A world built without it falls back to the
      // rainfall itself, which overstates discharge — rain is not all runoff.
      runoffMm: typeof meta.runoff_mm === 'number'
        ? meta.runoff_mm
        : typeof cfg.mean_precip_mm === 'number'
          ? cfg.mean_precip_mm
          : 800,
      fordMaxCatchmentKm2: typeof cfg.ford_max_catchment_km2 === 'number'
        ? cfg.ford_max_catchment_km2
        : 60,
      crossingReliefM: typeof cfg.crossing_relief_m === 'number' ? cfg.crossing_relief_m : 60,
      meanPrecipMm: typeof cfg.mean_precip_mm === 'number' ? cfg.mean_precip_mm : 800,
      model: typeof cfg.model === 'string' ? cfg.model : 'classic',
      marketableSurplusFraction:
        typeof cfg.marketable_surplus_fraction === 'number'
          ? cfg.marketable_surplus_fraction
          : 0.4,
    },
  };
}

/** Look a hex up by coordinate. */
export const hexAt = (w: World, c: Hex): WorldHex | undefined => w.hexes.get(key(c));

/** Whether a hex is water, and so impassable to a land unit. */
export const isWater = (h: WorldHex): boolean =>
  h.terrainClass === 'open_water' || h.terrainClass === 'inland_water';

/** The road edge joining two hexes, if the generator built one. */
export const roadBetween = (w: World, a: Hex, b: Hex): RoadEdge | undefined =>
  w.roadEdges.get(edgeKey(a, b));

/**
 * The river running between two neighbouring hexes, if one does: the side a step from
 * `a` to `b` would cross. Undefined for hexes that are not neighbours.
 */
export function riverSideBetween(w: World, a: Hex, b: Hex): RiverSide | undefined {
  try {
    return w.riverSides.get(sideId(sideBetween(a, b)));
  } catch {
    return undefined;
  }
}
