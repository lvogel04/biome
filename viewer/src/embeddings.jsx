import { useState } from 'preact/hooks'
import { mapSelection, shortModel, toPoint, toRevision, toSource } from './archive'
import { cn, url, Empty, Select } from './ui'
import { Quotes } from './trajectories'

function vector(point) {
  if (typeof point.vector === 'string') {
    const bytes = Uint8Array.from(atob(point.vector), (c) => c.charCodeAt(0))
    point.vector = new Float32Array(bytes.buffer)
  }
  return point.vector
}

function neighbors(points, current) {
  const query = vector(current)
  return points
    .filter((p) => p !== current)
    .map((p) => {
      const v = vector(p)
      let score = 0
      for (let i = 0; i < v.length; i++) score += v[i] * query[i]
      return { p, score: Math.max(-1, Math.min(1, score)) }
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, 10)
}

function sourceName(point) {
  const t = point.source.trajectory
  return t.title + (t.audit?.trajectories.length > 1 ? ' (branch ' + (t.branch + 1) + ')' : '')
}

export function BehavioralMap({ db, route }) {
  const [zoom, setZoom] = useState(1)
  const { target, targets, spaces, current, points } = mapSelection(db, route)
  if (!current)
    return (
      <Empty action="Investigations" href="#view=runs">
        No observations to map yet.
      </Empty>
    )
  const nearby = neighbors(points, current)
  const o = current.source
  const label = (model) =>
    targets.some((t) => t !== model && shortModel(t) === shortModel(model)) ? model : shortModel(model)
  const pointUrl = (e) => url(toPoint(e))
  return (
    <div class="flex flex-1 flex-col overflow-y-auto lg:flex-row">
      <section
        class="flex min-h-fit flex-1 flex-col gap-4 p-5 lg:min-h-0 lg:overflow-y-auto lg:p-7"
        aria-label="Behavioral map"
      >
        <div class="flex flex-wrap items-center gap-4">
          {targets.length === 1 ? (
            <h1 class="text-xl" title={target}>
              {label(target)}
            </h1>
          ) : (
            <Select
              label="Target model"
              className="text-lg"
              value={target}
              onChange={(model) => {
                setZoom(1)
                location.hash = url({ view: 'map', target: model })
              }}
            >
              {targets.map((model) => (
                <option value={model}>{label(model)}</option>
              ))}
            </Select>
          )}
          {spaces.length > 1 && (
            <Select
              label="Vector space"
              value={current.space}
              onChange={(space) => {
                setZoom(1)
                location.hash = pointUrl(spaces.find((s) => s.space === space))
              }}
            >
              {spaces.map((e) => (
                <option value={e.space}>
                  {e.embedding_model} ({e.dimensions}D)
                </option>
              ))}
            </Select>
          )}
          <Select
            label="Zoom"
            value={zoom}
            className="ml-auto text-xs text-zinc-500"
            onChange={(v) => setZoom(Number(v))}
          >
            {[1, 2, 4, 8, 16].map((n) => (
              <option value={n}>{n * 100}%</option>
            ))}
          </Select>
        </div>
        <Plot {...{ points, current, nearby, pointUrl, zoom }} key={current.space} />
      </section>
      <aside
        class="w-full shrink-0 space-y-7 border-t p-5 lg:w-96 lg:overflow-y-auto lg:border-l lg:border-t-0 lg:p-7 xl:w-1/3"
        key={current.embedding_id}
      >
        <div class="space-y-3">
          <Select
            className="text-xs text-zinc-500"
            label="Selected observation"
            value={current.embedding_id}
            onChange={(id) => (location.hash = pointUrl(db.embedding.get(Number(id))))}
          >
            {points.map((e, i) => (
              <option value={e.embedding_id}>
                Observation {i + 1} of {points.length}
              </option>
            ))}
          </Select>
          <h2 class="text-base leading-relaxed">{o.observation}</h2>
          <Quotes o={o} />
          <div class="space-y-2">
            <a class="link block" href={url(toSource(o.trajectory, o))}>
              {sourceName(current)}
            </a>
            {o.links.map((l) => (
              <a class="link block" href={url(toRevision(l.behavior, o.trajectory.run_id))}>
                {l.behavior.name}
              </a>
            ))}
          </div>
        </div>
        {nearby.length > 0 && (
          <section>
            <h2 class="border-b pb-3">Nearest neighbors</h2>
            {nearby.map(({ p, score }) => (
              <a class="entry items-start" href={pointUrl(p)}>
                <p class="line-clamp-3">{p.source.observation}</p>
                <span class="shrink-0 text-xs text-zinc-500" title="Cosine similarity">
                  {score.toFixed(3)}
                </span>
              </a>
            ))}
          </section>
        )}
      </aside>
    </div>
  )
}

function Plot({ points, current, nearby, pointUrl, zoom }) {
  const [hover, setHover] = useState(null)
  const close = nearby.slice(0, 5).map((n) => n.p)
  const axis = (key) => {
    const min = points.reduce((m, p) => Math.min(m, p[key]), Infinity)
    const max = points.reduce((m, p) => Math.max(m, p[key]), -Infinity)
    if (max - min < 1e-10) return () => 50
    const center = (min + max) / 2
    const origin = zoom === 1 ? center : current[key]
    return (point) => 50 + ((point[key] - origin) / (max - min)) * 86 * zoom * (key === 'x' ? 1 : -1)
  }
  const x = axis('x'),
    y = axis('y')
  return (
    <div class="relative flex min-h-96 flex-1 flex-col overflow-hidden">
      <div class="relative flex-1 overflow-hidden" onMouseLeave={() => setHover(null)}>
        <svg width="100%" height="100%" class="absolute inset-0" aria-hidden="true">
          {close.map((p) => (
            <line
              x1={x(current) + '%'}
              y1={y(current) + '%'}
              x2={x(p) + '%'}
              y2={y(p) + '%'}
              stroke="#99f6e4"
              strokeDasharray="4 4"
            />
          ))}
        </svg>
        {points.map((p) => {
          const active = p === current
          return (
            <a
              href={pointUrl(p)}
              key={p.embedding_id}
              aria-label={sourceName(p) + ' ' + p.source.observation}
              aria-current={active ? 'true' : undefined}
              onMouseEnter={() => setHover(p)}
              onMouseLeave={() => setHover(null)}
              onFocus={() => setHover(p)}
              onBlur={() => setHover(null)}
              class={cn(
                'absolute flex size-6 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full hover:z-20 focus:z-20',
                active && 'z-10',
              )}
              style={{ left: x(p) + '%', top: y(p) + '%' }}
            >
              <span
                class={cn(
                  'size-3 rounded-full border border-white bg-zinc-400',
                  close.includes(p) && 'size-3.5 bg-teal-400',
                  active && 'size-4 bg-teal-800 ring-4 ring-teal-200',
                  hover === p && 'ring-2 ring-teal-700',
                )}
              />
            </a>
          )
        })}
      </div>
      {hover && hover !== current && (
        <div class="pointer-events-none absolute inset-x-0 bottom-0 z-20 mx-auto max-w-lg rounded border bg-white p-3 text-sm">
          <p class="line-clamp-3">{hover.source.observation}</p>
        </div>
      )}
    </div>
  )
}
