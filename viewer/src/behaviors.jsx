import { useState } from 'preact/hooks'
import { toRevision, toSource, plural, behaviorMatches, latest } from './archive'
import { url, cn, Back, List, Row, Empty, Status, SearchBox, Select, Highlight } from './ui'
import { MapLinks, Quotes } from './trajectories'

export function Behaviors({ data, db, route }) {
  const [term, set] = useState('')
  const [status, filter] = useState('')
  const matches = data.revisions.filter((r) => (!status || r.status === status) && behaviorMatches(r, term))
  const current = matches.find((b) => b.revision === Number(route.id)) || matches[0]
  const items = latest(matches)
  const versions = db.revisions.filter((r) => r.behavior_id === current?.behavior_id)
  const statuses = [...new Set(data.revisions.map((r) => r.status))]
  return (
    <>
      <List
        title="Behaviors"
        selected={route.id && current}
        run={data.run}
        filters={
          <>
            <SearchBox value={term} set={set} placeholder="Find a behavior" />
            {statuses.length > 1 && (
              <Select label="Behavior status" value={status} onChange={filter} className="w-full">
                <option value="">All statuses</option>
                {statuses.map((s) => (
                  <option value={s}>{s[0].toUpperCase() + s.slice(1)}</option>
                ))}
              </Select>
            )}
          </>
        }
      >
        {items.map((b) => {
          const active = b.behavior_id === current.behavior_id
          const r = active ? current : b
          return (
            <Row key={r.behavior_id} href={url(toRevision(r, data.run?.run_id))} active={active}>
              {r.name}
            </Row>
          )
        })}
        {!current && (
          <Empty
            action="Clear filters"
            onClick={() => {
              set('')
              filter('')
            }}
          >
            No matching behaviors.
          </Empty>
        )}
      </List>
      {current && (
        <section class={cn('scroll md:block', !route.id && 'hidden')} key={current.revision}>
          <Back href={url({ view: 'runs', id: data.run?.run_id })}>Investigation R{data.run?.run_id}</Back>
          <div class="mx-auto max-w-5xl space-y-6 p-5 lg:p-8">
            <h1 class="text-2xl">{current.name}</h1>
            <div class="meta gap-4">
              <Status value={current.status} />
              {plural(current.occurrences, 'occurrence')}
              {versions.length > 1 && (
                <Select
                  value={current.revision}
                  label="Revision"
                  onChange={(value) => {
                    set('')
                    filter('')
                    location.hash = url(toRevision(db.revision.get(Number(value))))
                  }}
                >
                  {versions.map((v) => (
                    <option value={v.revision}>Revision v{v.revision}</option>
                  ))}
                </Select>
              )}
            </div>
            <p class="prose-copy">
              <Highlight text={current.definition.definition} term={term || route.term} />
            </p>
            <div class="grid gap-6 border-y py-5 lg:grid-cols-2">
              {[
                ['inclusion_criteria', 'Include'],
                ['exclusion_criteria', 'Exclude'],
              ].map(([key, title]) => (
                <div>
                  <h2 class="kicker">{title}</h2>
                  <ul class="space-y-3 leading-relaxed text-zinc-700">
                    {current.definition[key].map((c) => (
                      <li>
                        <Highlight text={c} term={term || route.term} />
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
            <section class="space-y-3">
              <h2 class="flex items-center gap-2 text-lg">Evidence</h2>
              {current.links.map((l) => {
                const o = l.source,
                  t = o.trajectory
                return (
                  <article class="space-y-4 border-b py-4">
                    <div class="flex items-start justify-between gap-2">
                      <a class="link" href={url(toSource(t, o))}>
                        {t.run_id !== data.run?.run_id && 'R' + t.run_id + ' '}
                        {t.title}
                        {t.audit?.trajectories.length > 1 && ' (branch ' + (t.branch + 1) + ')'}
                      </a>
                      <MapLinks o={o} />
                    </div>
                    <p class="font-medium leading-relaxed">{o.observation}</p>
                    <Quotes o={o} />
                    <div class="text-zinc-600">
                      <h3 class="mb-1 text-xs">
                        Investigator rationale{l.run_id !== data.run?.run_id && ' (R' + l.run_id + ')'}
                      </h3>
                      <p class="leading-relaxed">
                        <Highlight text={l.rationale} term={term || route.term} />
                      </p>
                      {l.variation_message_id && (
                        <a class="link mt-3" href={url(toSource(t, null, l.variation_message_id))}>
                          View reproduction cue
                        </a>
                      )}
                    </div>
                  </article>
                )
              })}
            </section>
          </div>
        </section>
      )}
    </>
  )
}
