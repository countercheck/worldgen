# The campaign layer

A refereed Napoleonic campaign played on a generated world. One referee runs the clock;
each commander is sent a link and sees only what their own troops have told them.

The ruleset is the **Napoleonic Campaign Rules (1 km hexes) v4**, a simplification of
*Vol de l'Aigle*. `worldgen` generates at 1 hex = 1 km and the rules are written at 1 hex =
1 km, so there is no conversion factor anywhere: the speed table is in km/h, which on this
grid is also hexes per hour.

- **Where it lives:** `campaign/`, a TypeScript workspace of three packages.
- **What it is not:** a battle game. Combat is deferred; this is the layer above it —
  marching, finding the enemy, and getting orders to people.

---

## What the game is about

Almost everything here exists to make one thing true: **a commander does not know where
anything is.**

| They can see | How |
|---|---|
| The formation they ride with | It is in front of them |
| The ground | Everybody has a map — terrain fog is off by default |
| Their own corps | Where they *last heard* it was, by rider, hours ago |
| The enemy | Where somebody saw a column, labelled by their own staff |
| Whether their orders arrived | Only if somebody writes back |

That last row is the mechanic rather than a missing feature. A despatch takes real time,
can be intercepted, and its sender is never told what became of it.

### Orders are prose

The engine executes nothing on its own. A commander writes *"Move on Quatre Bras with all
speed"*; the referee reads it, decides what that commander's subordinate makes of it, and sets a
march. Two consequences worth knowing before playing:

- **A captured despatch is intelligence**, not a coordinate dump.
- **The referee's evening is reading post and pointing at ground.** The console is built
  around making that one motion — the arriving despatch and the control that sets the
  addressee's task are on the same card.

---

## Running it

### From source, for development

Two processes, because that is what gives hot reloading. Vite serves the client and
proxies `/api` to the server, so everything is same-origin and there is no CORS story.

```bash
cd campaign
npm ci
npm run dev            # client on :5173, server on :3000
```

Open <http://localhost:5173>. The front page can build a demonstration campaign with a
world it carries, so there is something to look at before you have generated anything.

### In a container, for actually playing

One image, one process, one port, one file on disk.

```bash
docker build -t campaign -f campaign/Dockerfile .
docker run -p 3000:3000 -v campaign-data:/data campaign
```

Open <http://localhost:3000>. The volume is the campaign: an append-only event log in
SQLite.

Back it up with `VACUUM INTO` rather than by copying the file. The database runs in WAL
mode, so the committed state is spread across `campaign.db` and `campaign.db-wal`, and
copying the first alone gets whatever was last checkpointed — a campaign missing its most
recent evening, which opens cleanly and so is not noticed until it is restored.

```bash
node server/dist/backup.js /data/campaign.db /data/backup-2026-09-20.db
```

For hosting it somewhere rather than running it at home, see `deploy/README.md`.

| Variable | Default | What it does |
|---|---|---|
| `PORT` | `3000` | |
| `HOST` | `127.0.0.1` | The image sets `0.0.0.0`, because inside a container the loopback answers nothing |
| `CAMPAIGN_DB` | `./campaign.db` | The image sets `/data/campaign.db` |
| `CAMPAIGN_CLIENT` | unset | Where the built client is. Unset means "do not serve it" |
| `CAMPAIGN_BODY_LIMIT` | `16777216` | The world upload ceiling, in bytes. A 32x32 world is 641 KB and a 64x64 about 2.5 MB |
| `TRUST_PROXY` | unset | `true` behind a reverse proxy, or a comma-separated list of addresses to believe. Without it every client behind the proxy shares one rate-limit bucket |
| `CAMPAIGN_RATE_LIMIT` | on | `off` disables rate limiting entirely |
| `CAMPAIGN_RATE_GLOBAL` | `600` | Requests per minute per address |
| `CAMPAIGN_RATE_CREATE` | `5` | Campaign creations per minute per address |

---

## Setting a campaign up

1. **Generate a world.** Use `--model organic`: the crossing stage only runs in that
   model, so a `classic` world has none of its fords, and a major river there can be
   crossed only where a road does. The world must be schema 2.0, with rivers along
   hexsides: an older `world.json` is refused, and a campaign stored on one answers
   `410 Gone` with a message to start again on a regenerated map, since a campaign cannot
   move to a new world.

   ```bash
   python3 -m worldgen.cli generate --seed 42 --width 64 --height 64 \
       --model organic --output-dir ./output
   ```

   The world lands at `./output/world.json`, alongside the rendered plates. At 64x64 that
   file is about 2.5 MB, which is why `CAMPAIGN_BODY_LIMIT` is what it is.

2. **Create the campaign** in the browser, uploading `./output/world.json`. You are handed the
   referee's link, and it is shown once — the token is stored only as a hash, so a lost
   link is reissued rather than recovered.

3. **Put formations on the map, and appoint troops to them.** A join link names a *seat*, and
   there are no seats until there are commanders, which is also the order a real game is
   prepared in.

4. **Issue a link per commander** somebody is going to play, and send it to them.

Join links are URL fragments — `#/j/<campaign>/<token>` — so the token never reaches a
server log, a proxy log, or anybody's browser history in a form that gets sent anywhere.

---

## Running an evening

The referee's controls, in the order they get used:

- **Run** — advance until something needs a decision, rather than guessing at an interval
  and finding out afterwards that two corps met each other ninety minutes in.
- **The queue** — what stopped the clock, and who it belongs to. Each row can march its
  formation somewhere or be marked dealt with. A player's note to the referee lands here
  too, at once and out of the game.
- **The post** — every despatch, with routes and fates. The only place either is visible.
- **Seat switching** — a referee holds every link, so they can read the game through any
  commander's eyes and adjudicate from *that commander's* information rather than from the map.

A commander's screen is their post, their formations with an hour against each, and the ground.
They write prose, forward what somebody else should see, and can write to the referee directly
when they need a ruling.

---

## The rules, as implemented

Everything below is config, in `shared/src/config.ts`. The ruleset is still moving, so a
revision should be an edit rather than a build.

**Movement** is a flat km/h lookup over four terrain grades — Highway, Road, Off-road, Bad
Going — with no gradient term and no movement points. A road edge decides the grade;
`PRIMARY` is Highway and everything else metalled is Road.

**A division is a column, not a counter.** At its own spacing it is between about 2.6 and
18 km of road, which on this grid is that many hexes. It is exposed along all of them, its
recon zone is measured from all of them, and its tail takes `columnLength / speed` hours to
close up. This is where most of the interesting behaviour comes from.

**Rivers run along hexsides, and are two-tier.** A crossing is a step from one hex to the
next across a river side (`riverSideBetween`); a march along a bank crosses nothing. Major
means navigable — discharge, catchment × the world's `runoffMm`, at or over the same
threshold the generator used to decide what to ship grain down. Delay is charged per
division, so a corps queues at a bridge.

| | Major river | Minor river |
|---|---|---|
| Bridge, or a road across | 1 h | free |
| Ford | 1 h — rare: the generator keeps only the slackest reaches | 1 h, wading anywhere |
| Otherwise | blocked (`major_river_unbridged`) unless pontooneers | — |
| Rapids or a cataract | — | blocked (`white_water_unbridged`) unless pontooneers |

Both blocks are soft: a referee modelling a hard frost or a boat bridge the map does not
know about can let a unit across. A road across a river counts as a bridge — if the
generator ran a road over the water, it built whatever the road needed to get across.

A **courier** is one rider, who fords where a column cannot: a bridge or a road across is
free, a ford or a minor river costs `fordHours`, and a major river without a ford or white
water costs `courierMajorCrossingHours` rather than being impassable.

Under terrain fog, a river side is known if either hex beside it is known.

**Across a river nobody can cross, forces observe and do not engage.** That is a major river
with no bridge, road or ford, or white water on a minor one. A battle declared on ground
with such a river running through it is refused (`river_between_forces`), softly, so a
referee with a boat bridge or two separate fights in mind can still declare it.

**Reconnaissance** is one hex from the column, two with Scout. No line of sight, no
occlusion — a ridge hides nothing. The rules ask for terrain to mute the sound of guns and
that one clause is not modelled, being the only place the ruleset wants occlusion. The one
thing that does stop it is a river nobody can cross: a column sees the far bank, but its
scouts cannot get over to look further, so the zone ends there.

**Couriers** ride at 10 km/h on roads, 24 hours a day, taking the least-*time* path. Passing
an enemy column they throw a die, plus one for cavalry, one for a scouting formation, one
for a division: a single `1` stops the rider, two lose the paper to the enemy. The dice are
recorded in the event, so a referee can show them.

**Formations whose columns touch** hand paper over instantly and cannot be intercepted,
which is the mechanical reward for concentrating.

**Who may be written to.** A commander's direct superior, their direct subordinates, and
anyone on their own side whose column is inside their recon zone. Nobody else: a corps out
of sight is reached through the common superior, one link at a time, which is slow on
purpose. There is one kind of despatch, so an order is a despatch with orders in it. Nothing
passes itself down the chain: a despatch arriving at a commander nobody is playing goes to
the referee's queue like any other. This rule is hard, so not even the referee can force a
despatch past it.

### Supply

The full design and the reasons for it are in `campaign/SUPPLY-PLAN.md`; this is what a
referee needs at the table.

**Kinds of supply are whatever the scenario registers.** The Napoleonic default has two,
each kept as an absolute pool rather than VdA's percentage, and shown to players as time:

| Kind | Kept in | Carried | Used | Running low | Empty |
|---|---|---|---|---|---|
| Food | soldier-days | 7 days a man | 1 a man a day, × the ration level | under 2 days | forced onto *starving* |
| Equipment | soldier-hours of combat | 20 hours a man | 1 a man per hour of fighting, × the ammunition level | under 5 hours | cannot fight |

A pool shrinks with nothing but use: losses leave the same bread to fewer mouths. Its
fullness gives VdA's battle dice, −1 to +1 for each kind, summed and rounded away from
zero — which reproduces the rules' 5 × 5 table cell for cell.

**Ration and ammunition levels are standing orders**, kept on the formation until changed
and flagged in every report while not the default.

| Food | Eats | Dice | Fatigue a march hour | A day |
|---|---|---|---|---|
| generous | 1.5 | 0 | 0 | +2 morale; fatigue recovers ×1.25 at rest |
| full | 1 | 0 | 0 | — |
| half | 0.5 | −1 | +0.5 | −1 morale; no recovery at rest |
| quarter | 0.25 | −2 | +1 | −3 morale; no recovery at rest |
| starving | 0 | −3 | +2 | −5 morale, +5 fatigue; no recovery |

Ammunition is *sparing* (0.7, −1 die), *normal*, or *free* (1.5, +1 die). A commander sets
the level of the formation they ride with, and it reaches every formation of theirs whose
column touches it; anyone further off gets it by despatch. Only the referee can impose
starving.

**A formation eats once a day**: at the hour it makes camp, or at midnight if it made
none. What it needs comes first from foraging, then from its wagons. A formation that
cannot be fed in full goes onto *starving* and remembers its ordered level; the first day
it is fed in full it goes back. An order given while starving changes the level it goes
back to. On contact a starving formation disengages, and surrenders only if broken; the
referee's contact decision says so.

**Foraging** in occupation is open to every formation; on the march and at rest it needs
the `foraging` trait — the French way of living off the country while moving, where other
armies of the period waited for their wagons (`forageWithoutTrait`). It reaches out from
where the troops stand:

| Formation | Reach | |
|---|---|---|
| march | 0 | the road it is on |
| rest | 1 hex | about 7 hexes round a camp |
| occupation | 3 hexes | about 37 hexes — VdA's 5 × 10 km, and the way an army lives off the country |
| battle, rout | none | |

Each hex holds what the generator's rural population grows, in two tiers: the **surplus**
that goes to market, which can be taken every day at no cost, and the growers' own
**reserve**, which foragers take only once the surplus is gone, unless the scenario
forbids it (`forageConfiscates`). Taking the reserve **ravages** the hex. Ravaged country
gets back 20% a month from April to October and nothing in winter, and not at all while
troops stand on it — so at campaign scale, ravaged is close to permanent. A town's people
add to its hex's reserve (`townForageShare`), so occupying a town feeds well and strips it.

`forageYieldMultiplier` (24) is calibrated against VdA's forage table: a division camped in
the richest tenth of the map finds its whole day from the surplus, and one in poor country
about a tenth. The *Foraged country* map layer shows what has been stripped: the referee
sees all of it, and a commander sees what is in sight now and the rest as it looked when
they last saw it. Foraging
covers the day's need and never refills the wagons; restocking is depots and convoys, which
are not built yet.

**Fighting** is entered by the referee as hours fought: it uses ammunition at the
formation's level and adds a point of fatigue an hour.

**Garrisons** are divisions posted to a settlement by the referee, recalled when ordered to
march. A posting changes nothing about how they eat. Anything smaller than a division is a
picket, not a formation.

**Time.** The clock has a calendar (`startDate`), which the seasons of recovery read.

---

## How it is built

```
campaign/
  shared/   the engine: types, hex math, rules, the reducer. No I/O, no DOM.
  server/   Fastify + SQLite. The fog authority.
  client/   Vite + React + Canvas. Draws what it is sent and nothing else.
```

### The fog is server-side, and that shapes everything

If the client received the world and filtered it for display, anyone with developer tools
would have the whole map. So there is exactly one function that turns state into something
a client may see — `viewFor` — and no route may reach for state directly.

The tests that matter most are `server/test/leakage.test.ts`. They assert against the
**serialised response bytes** rather than the object graph, because a getter or an
accidentally-enumerable field sails straight past a structural assertion, and they assert
*absence*: not that Ney can see their own division, but that Wellington's is nowhere in the
payload.

Three redactions are load-bearing enough to name:

- **A despatch's route** is the path to where its addressee actually is, so showing a
  sender their own rider's route would tell them exactly where their detached corps stands. It
  is referee-only, and so is anything derived from it — a delivery estimate is a distance,
  and a distance is a position.
- **A despatch's fate** is never shown to its sender. They learn it arrived only if the
  addressee writes back, and that is another despatch, which can also be lost.
- **A contact never names the formation it is a sighting of.** It carries the observing
  commander's own label, so two sightings hours apart cannot be correlated for free — that
  correlation is what these rules make you buy with a patrol.

### Event sourcing

A campaign is an append-only log; state is the fold of it. Snapshots are cache and deleting
them is a valid recovery.

```
check (cmd, state, world) -> Violation[]      pure, mutates nothing
decide(cmd, state, world, rng) -> Event[]     pure given rng
reduce(state, event) -> state                 pure, total, no rng
```

**Dice are recorded, not re-rolled.** An interception event carries the dice that decided
it, so replay reproduces a campaign exactly regardless of engine or platform, and the log
reads as an account of what happened rather than a seed nobody can interpret.

That buys the referee rewind, after-action review, and an audit of every rule that was
bent — which is the other half of the design: **hard and soft violations are not the same
axis as strict and open.** A soft violation is a rule of the game and a referee may bend
any of them; a hard one is a rule of arithmetic — a hex that is not on the map, a unit that
does not exist — and is refused at every setting, including `force`. That is what makes
permissive bookkeeping a safe mode rather than an unvalidated one.

### Testing

```bash
cd campaign
npm run typecheck      # tsc --build. The strict flags catch real fog bugs.
npm run lint
npm run build          # required before the tests: the suites import @campaign/shared
npm test               # by its built dist/
```

CI runs all four on every push, and the gate that branch protection points at waits for
both languages.

---

## What is deferred

Combat itself, depots, convoys and lines of communication, capture and plunder, the
terrain muting of gunfire, and sub-commander personalities (who would choose an NPC's
rations; the referee does for now). Depots are one more source feeding a formation's
pools, so they are an addition to the supply rules rather than a migration.

The largest deferred piece is the **issued map**: a per-faction survey, generated once, that
is accurate about coastlines, elevation, major rivers and highways and *wrong* about minor
roads, fords, river courses and the exact placement of villages. It turns terrain fog from
darkness into doubt, which is the version worth having — a column reaches where the bridge
should be and finds a river. The masking machinery it needs is built and still tested;
`terrainFog` is the switch.
