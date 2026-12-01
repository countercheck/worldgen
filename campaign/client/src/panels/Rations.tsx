/**
 * Orders about supply: what a formation is put on, and — for the referee — the fighting it
 * did and the town it holds.
 *
 * A commander gives rations and ammunition orders to the formation they ride with, and they
 * reach every formation of theirs touching it. Anyone further off gets them by despatch,
 * which is the referee's to set from here on reading it.
 */

import { useState } from 'react';

import { disciplineOf, type CampaignConfig, type Unit } from '@campaign/shared';

import { copy } from '../copy.js';
import { levelName, supplyName } from '../supply.js';

/** Run an order, show its refusal if it has one, and hold the form while it is out. */
function useSend(): {
  busy: boolean;
  error: string | null;
  send: (go: () => Promise<string | null>) => void;
} {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const send = (go: () => Promise<string | null>): void => {
    setBusy(true);
    setError(null);
    // A refusal comes back as a sentence; a 403 or a dropped connection comes back thrown.
    void go()
      .then(setError, (err: Error) => setError(err.message))
      .finally(() => setBusy(false));
  };
  return { busy, error, send };
}

export function RationsPanel({
  unit,
  cfg,
  forReferee,
  onOrder,
}: {
  unit: Unit;
  cfg: CampaignConfig;
  forReferee: boolean;
  onOrder: (supply: string, level: string, cascade: boolean) => Promise<string | null>;
}) {
  const { busy, error, send } = useSend();
  const [passDown, setPassDown] = useState(true);
  // Only kinds with more than one level are worth a control.
  const kinds = Object.values(cfg.supplyKinds).filter((k) => Object.keys(k.disciplines).length > 1);
  if (kinds.length === 0) return null;

  return (
    <section className="panel-section">
      <h3>{copy.supply.ordersHeading}</h3>
      <p className="muted small">{forReferee ? copy.supply.blurbReferee : copy.supply.blurbOwn}</p>
      <div className="hours-grid">
        {kinds.map((kind) => {
          const forced = unit.forcedFrom !== undefined && Object.hasOwn(unit.forcedFrom, kind.id);
          // What the order stands at: while starving, the level it goes back to.
          const ordered = forced
            ? (unit.forcedFrom![kind.id] ?? kind.defaultDiscipline)
            : (unit.disciplines[kind.id] ?? kind.defaultDiscipline);
          const levels = Object.keys(kind.disciplines).filter(
            // A commander never offers starving; a referee may impose it.
            (l) => forReferee || !disciplineOf(kind, l).forcedOnly,
          );
          return (
            <label key={kind.id}>
              <span>{supplyName(kind.id)}</span>
              <select
                aria-label={supplyName(kind.id)}
                value={ordered}
                disabled={busy}
                onChange={(e) =>
                  send(() => onOrder(kind.id, e.target.value, forReferee ? passDown : true))
                }
              >
                {levels.map((l) => (
                  <option key={l} value={l}>
                    {levelName(l)}
                  </option>
                ))}
              </select>
            </label>
          );
        })}
      </div>
      {forReferee && (
        <label className="choice">
          <input
            type="checkbox"
            checked={passDown}
            disabled={busy}
            onChange={(e) => setPassDown(e.target.checked)}
          />
          <span className="choice-label">{copy.supply.passDown}</span>
        </label>
      )}
      {unit.forcedFrom !== undefined && Object.keys(unit.forcedFrom).length > 0 && (
        <p className="muted small">{copy.supply.forcedNote}</p>
      )}
      {error !== null && <p className="bad small">{error}</p>}
    </section>
  );
}

export function RefereeSupplyPanel({
  town,
  posted,
  onCombat,
  onPost,
  onRecall,
}: {
  /** The settlement the formation's head stands in, if any. */
  town: string | null;
  posted: boolean;
  onCombat: (hours: number) => Promise<string | null>;
  onPost: () => Promise<string | null>;
  onRecall: () => Promise<string | null>;
}) {
  const { busy, error, send } = useSend();
  const [hours, setHours] = useState(1);
  const valid = Number.isFinite(hours) && hours > 0 && hours <= 24;

  return (
    <section className="panel-section">
      <h3>{copy.supply.refereeHeading}</h3>
      <p className="muted small">{copy.supply.fightBlurb}</p>
      <div className="hours-grid">
        <label>
          <span>{copy.supply.foughtFor}</span>
          <input
            type="number"
            min={1}
            max={24}
            step={1}
            value={hours}
            disabled={busy}
            onChange={(e) => setHours(Number(e.target.value))}
          />
        </label>
      </div>
      <div className="despatch-actions">
        <button disabled={busy || !valid} onClick={() => send(() => onCombat(hours))}>
          {copy.supply.recordFight}
        </button>
        {posted ? (
          <button disabled={busy} onClick={() => send(onRecall)}>
            {copy.supply.recall}
          </button>
        ) : (
          <button
            disabled={busy || town === null}
            title={town === null ? copy.supply.notInTown : undefined}
            onClick={() => send(onPost)}
          >
            {copy.supply.post}
          </button>
        )}
      </div>
      {posted && town !== null && <p className="muted small">{copy.supply.postedIn(town)}</p>}
      {error !== null && <p className="bad small">{error}</p>}
    </section>
  );
}
