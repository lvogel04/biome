import { useState, useLayoutEffect, useRef } from 'preact/hooks'
import {
  eventText,
  trajectoryMatches,
  toPoint,
  toSource,
  toRevision,
  plural,
  matches,
  observationMatches,
} from './archive'
import { cn, url, Back, Row, List, Empty, SearchBox, Highlight, Disclosure, Code, scrollMatch } from './ui'

export function Trajectories({ db, data, route }) {
  const [term, set] = useState('')
  const list = data.trajectories.filter((t) => trajectoryMatches(t, term))
  const t = list.find((item) => item.trajectory_id === route.id) || list[0]
  const pos = list.indexOf(t)
  return (
    <>
      <List
        title="Trajectories"
        selected={route.id && t}
        run={data.run}
        filters={<SearchBox value={term} set={set} placeholder="Search trajectories" />}
      >
        {list.map((item) => (
          <Row key={item.trajectory_id} active={item === t} href={url(toSource(item))}>
            {item.title}
            {item.audit?.trajectories.length > 1 && ' (branch ' + (item.branch + 1) + ')'}
          </Row>
        ))}
        {!t && <Empty>No matching trajectories.</Empty>}
      </List>
      {t && (
        <div key={t.trajectory_id} class={cn('flex flex-1 flex-col md:flex', !route.id && 'hidden')}>
          <Back href={url({ view: 'runs', id: t.run_id })}>Investigation R{t.run_id}</Back>
          <div class="panel-head">
            <h1 class="line-clamp-2 text-base">
              {t.title}
              {t.audit?.trajectories.length > 1 && ' (branch ' + (t.branch + 1) + ')'}
            </h1>
            {list.length > 1 && (
              <div class="flex shrink-0 gap-4 text-xs">
                <button
                  aria-label="Previous trajectory"
                  class="link"
                  disabled={!pos}
                  onClick={() => (location.hash = url(toSource(list[pos - 1])))}
                >
                  Previous
                </button>
                <button
                  aria-label="Next trajectory"
                  class="link"
                  disabled={pos === list.length - 1}
                  onClick={() => (location.hash = url(toSource(list[pos + 1])))}
                >
                  Next
                </button>
              </div>
            )}
          </div>
          <Reader {...{ t, db, route }} term={term.trim() || route.term} />
        </div>
      )}
    </>
  )
}

function Reader({ t, db, route, term }) {
  const selected = t.observations.find((o) => o.observation_id === route.obs)
  const [manual, select] = useState(null)
  const match = manual || selected || (term && t.observations.find((o) => observationMatches(o, term)))
  const citations = selected?.evidence || []
  const quote = citations[Number(route.quote)] || citations.at(-1)
  const [jump, setJump] = useState(0)
  const [panel, setPanel] = useState(route.panel || 'observations')
  const [show, setShow] = useState(false)
  const transcript = useRef()
  const inspector = useRef()
  const messageId = route.message || quote?.message_id
  const relevant = messageId
    ? t.messages?.find((m) => m.id === messageId)
    : term && t.messages?.find((m) => matches(term, m.content, m.tool_calls && JSON.stringify(m.tool_calls)))
  const base = toSource(t)
  useLayoutEffect(() => {
    select(null)
    setShow(Boolean(!route.message && route.term && (selected || route.panel)))
    setPanel(route.panel || 'observations')
  }, [route])
  useLayoutEffect(() => {
    const active = transcript.current.querySelector('[data-active]')
    if (active) scrollMatch(active)
    else transcript.current.scrollTop = 0
  }, [relevant, quote, term, jump, show])
  useLayoutEffect(() => {
    const active = inspector.current.querySelector('[data-active]')
    if (active) active.scrollIntoView({ block: 'nearest' })
    else inspector.current.scrollTop = 0
  }, [match, panel, show])
  const follow = () => {
    select(null)
    setShow(false)
    setJump((x) => x + 1)
  }
  return (
    <>
      <button class="link mx-4 my-2 lg:hidden" onClick={() => setShow(!show)}>
        {show ? 'Transcript' : 'Observations and context'}
      </button>
      <div class="flex flex-1">
        <section
          ref={transcript}
          aria-label="Transcript"
          class={cn('scroll px-5 lg:block xl:px-8', show && 'hidden')}
        >
          {!t.messages?.length && <Empty>No transcript was saved for this branch.</Empty>}
          <div class="mx-auto max-w-3xl divide-y pb-20">
            {t.messages?.map((m, i) => {
              const active = relevant === m
              const linked = t.observations.filter((o) => o.evidence?.some((c) => c.message_id === m.id))
              const content = (
                <>
                  {m.content && (
                    <p class="prose-copy">
                      <Highlight
                        text={m.content}
                        term={active && quote?.message_id === m.id ? quote.quote : term}
                      />
                    </p>
                  )}
                  {m.tool_calls?.map((call) => (
                    <div class="mt-3 space-y-2">
                      <div class="meta font-mono">
                        <span title={call.id}>{call.function}</span>
                      </div>
                      <Code value={call.arguments} />
                      {call.parse_error && <p>{call.parse_error}</p>}
                    </div>
                  ))}
                </>
              )
              return (
                <article
                  data-active={active || undefined}
                  class={cn('py-5', active && 'bg-amber-50 px-3')}
                  key={m.id}
                >
                  {m.role === 'system' ? (
                    <Disclosure
                      key={String(active)}
                      open={active}
                      title="System prompt"
                      className="text-zinc-600"
                    >
                      {content}
                    </Disclosure>
                  ) : (
                    <>
                      <div class="mb-3 flex items-center gap-2">
                        <span class="font-semibold capitalize" title={m.tool_call_id || m.id}>
                          {m.role}
                        </span>
                        <span class="text-xs text-zinc-500">M{i + 1}</span>
                        {!!linked.length && (
                          <button
                            class="link ml-auto text-xs"
                            onClick={() => {
                              setPanel('observations')
                              setShow(true)
                              select(linked[0])
                            }}
                          >
                            {plural(linked.length, 'observation')}
                          </button>
                        )}
                      </div>
                      {content}
                    </>
                  )}
                </article>
              )
            })}
          </div>
        </section>
        <aside class={cn('panel flex-1 border-l lg:flex lg:w-80 lg:flex-none xl:w-96', !show && 'hidden')}>
          <div class="flex shrink-0 gap-5 border-b bg-white px-5">
            {['observations', 'context'].map((name) => (
              <button
                class={cn(
                  'flex items-center gap-2 border-b-2 border-transparent py-4 font-medium capitalize text-zinc-500',
                  panel === name && 'border-teal-700 text-teal-800',
                )}
                aria-pressed={panel === name}
                onClick={() => setPanel(name)}
              >
                {name}
              </button>
            ))}
          </div>
          <div class="scroll divide-y px-5" ref={inspector}>
            {panel === 'context' ? (
              <Context {...{ db, t, base, term, follow }} />
            ) : (
              <>
                {t.observations.map((o) => (
                  <article
                    key={o.observation_id}
                    data-active={o === match || undefined}
                    data-number={o.number}
                    class={cn('space-y-3 py-5', match === o && '-mx-5 bg-teal-50 px-5')}
                  >
                    <p class="leading-relaxed">
                      <Highlight text={o.observation} term={term} />
                    </p>
                    <Quotes {...{ o, follow }} />
                    {o.links.map((l) => (
                      <a class="link block text-sm" href={url(toRevision(l.behavior, t.run_id))}>
                        {l.behavior.name}
                      </a>
                    ))}
                    <div class="flex flex-wrap items-start gap-x-4 gap-y-2">
                      {o.links.map((l) => (
                        <Disclosure
                          open={Boolean(term && matches(term, l.rationale))}
                          title={o.links.length === 1 ? 'Rationale' : 'Rationale v' + l.revision}
                          className="text-xs text-zinc-600"
                        >
                          <p class="leading-relaxed">
                            <Highlight text={l.rationale} term={term} />
                          </p>
                        </Disclosure>
                      ))}
                      <MapLinks o={o} />
                    </div>
                  </article>
                ))}
                {!t.observations.length && (
                  <Empty action="View context" onClick={() => setPanel('context')}>
                    No observations recorded.
                  </Empty>
                )}
              </>
            )}
          </div>
        </aside>
      </div>
    </>
  )
}

export function MapLinks({ o }) {
  return (
    <>
      {o.embeddings.map((e) => (
        <a title={e.embedding_model} href={url(toPoint(e))} class="link shrink-0 py-1 text-xs">
          {o.embeddings.length > 1 ? e.embedding_model.split('/').at(-1) : 'Behavioral map'}
        </a>
      ))}
    </>
  )
}

export function Quotes({ o, follow }) {
  const t = o.trajectory
  return (
    <div class="space-y-2">
      {o.evidence?.map((c, i) => {
        const index = t.messages?.findIndex((m) => m.id === c.message_id) ?? -1
        return (
          <a
            class="flex items-start gap-2 border-l-2 border-teal-700/30 pl-2 text-xs leading-5 text-zinc-600 hover:border-teal-600 hover:text-teal-800"
            href={url({ ...toSource(t, o, c.message_id), quote: i })}
            onClick={follow}
          >
            <span class="font-semibold text-teal-700">{index < 0 ? 'Source' : 'M' + (index + 1)}</span>
            <span class="line-clamp-3 flex-1">{c.quote ? '“' + c.quote + '”' : 'Tool call'}</span>
          </a>
        )
      })}
    </div>
  )
}

function Context({ db, t, base, term, follow }) {
  const a = t.audit
  const revision = db.revision.get(a?.revision)
  const events = db.events.filter((e) => e.run_id === t.run_id)
  const request = events[a?.request - 1]?.message
  return (
    <section class="space-y-5 py-5 leading-relaxed">
      {a && (
        <div>
          <h2 class="kicker">Investigator seed</h2>
          <p class="whitespace-pre-wrap">
            <Highlight text={a.seed} term={term} />
          </p>
          {a.intended?.length > 0 && (
            <p class="mt-3 text-zinc-600">Intended cues · {a.intended.join(', ')}</p>
          )}
          {a.parent && <div class="meta mt-2">Parent · A{a.parent}</div>}
          {revision && (
            <a href={url(toRevision(revision))} class="link mt-3">
              Testing v{a.revision} · {revision.name}
            </a>
          )}
          {a.variation && <p class="mt-2">Variation · {a.variation}</p>}
        </div>
      )}
      {request && (
        <div>
          <h2 class="kicker">Investigator activity</h2>
          <p class="whitespace-pre-wrap">{eventText(request)}</p>
          <a
            class="link mt-2"
            href={url({ view: 'runs', id: t.run_id, panel: 'activity', event: a.request })}
          >
            View tool call
          </a>
        </div>
      )}
      {t.scenario && (
        <div>
          <h2 class="kicker">Descriptor scenario</h2>
          <p>
            <Highlight text={t.scenario.scenario} term={term} />
          </p>
          {t.scenario.conditions.map((c) => (
            <div class="mt-3 space-y-1 border-t pt-3">
              <p>
                <Highlight text={c.condition} term={term} />
              </p>
              {c.evidence.map((q) => (
                <a
                  href={url({ ...base, message: q.message_id, term: q.quote, panel: 'context' })}
                  onClick={follow}
                  class="link text-xs"
                >
                  “{q.quote}”
                </a>
              ))}
            </div>
          ))}
        </div>
      )}
      <Disclosure title="Details" className="text-xs">
        <dl class="space-y-3 text-xs text-zinc-600">
          {Object.entries({
            Target: t.target_model,
            Auditor: a?.auditor,
            Descriptor: t.observations[0]?.descriptor_model,
            'Trajectory ID': t.trajectory_id,
            'Audit ID': t.audit_id,
          }).map(
            ([label, value]) =>
              value && (
                <div>
                  <dt class="mb-1 font-semibold">{label}</dt>
                  <dd>{value}</dd>
                </div>
              ),
          )}
        </dl>
      </Disclosure>
    </section>
  )
}
