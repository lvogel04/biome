import { useState, useLayoutEffect, useRef } from 'preact/hooks'
import { branchName, eventText, runName, shortModel, matches, toSource, toRevision, latest } from './archive'
import {
  Code,
  Disclosure,
  List,
  Row,
  Back,
  SearchBox,
  Status,
  url,
  cn,
  Highlight,
  Count,
  scrollMatch,
  Empty,
} from './ui'

export function Investigations({ db, route, data }) {
  const [term, setTerm] = useState('')
  const runs = db.runs.filter((r) => matches(term, 'R' + r.run_id, r.target_model, runName(r), r.status))
  return (
    <>
      <List
        title="Investigations"
        selected={route.panel !== 'list'}
        filters={
          db.runs.length > 1 && <SearchBox placeholder="Find an investigation" value={term} set={setTerm} />
        }
      >
        {runs.map((r) => (
          <Row active={r === data.run} key={r.run_id} href={url({ view: 'runs', id: r.run_id })}>
            <div class="space-y-1.5 px-1">
              <div class="meta justify-between">
                <span>R{r.run_id}</span>
                {r.created && <time dateTime={r.created}>{r.created.slice(0, 10)}</time>}
              </div>
              <div class="line-clamp-2" title={r.settings?.objective || r.target_model}>
                {runName(r)}
              </div>
              {r.settings && (
                <div class="meta" title={r.target_model}>
                  {shortModel(r.target_model)}
                </div>
              )}
            </div>
          </Row>
        ))}
        {!runs.length && <Empty>No matching investigations.</Empty>}
      </List>
      <section key={data.run?.run_id} class={cn('panel flex-1 md:flex', route.panel === 'list' && 'hidden')}>
        <Back href={url({ view: 'runs', id: data.run?.run_id, panel: 'list' })}>All investigations</Back>
        <Overview {...{ db, route, data }} />
      </section>
    </>
  )
}

function Overview({ db, route, data }) {
  const { run: r, trajectories, revisions } = data
  const mine = (x) => x.run_id === r?.run_id
  const audits = db.audits.filter(mine)
  const notes = db.notes.filter(mine)
  const events = db.events.filter(mine)
  const behaviors = latest(revisions)
  const activity = route.panel === 'activity' && events.length > 0
  const ref = useRef()
  useLayoutEffect(() => {
    if (route.event || route.note || route.term) scrollMatch(ref.current.querySelector('[data-match], mark'))
    else ref.current.scrollTop = 0
  }, [route])
  const run = r?.run_id
  const cfg = r?.settings
  const overview = { view: 'runs', id: run }
  return (
    <div class="scroll" ref={ref}>
      <div class="mx-auto max-w-5xl space-y-6 px-5 py-7 sm:px-8 sm:py-8">
        {r && (
          <section class={cn('space-y-3', !cfg && !events.length && r.status === 'imported' && 'md:sr-only')}>
            <h1 class="text-xl" title={r.target_model}>
              {runName(r)}
            </h1>
            {(cfg || events.length > 0 || r.status !== 'imported') && (
              <div class="meta gap-x-4">
                {cfg && (
                  <span class="md:hidden" title={r.target_model}>
                    {shortModel(r.target_model)}
                  </span>
                )}
                {r.status !== 'imported' && <Status value={r.status} />}
                {cfg && (
                  <span>
                    {audits.length}/{cfg.max_audits} audits
                  </span>
                )}
                {cfg && (
                  <Disclosure title="Models">
                    <dl class="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 py-3">
                      {['target', 'model', 'auditor', 'descriptor', 'embedder'].map((k) => (
                        <>
                          <dt class="capitalize">{k === 'model' ? 'Investigator' : k}</dt>
                          <dd>{k === 'target' ? r.target_model : cfg[k]}</dd>
                        </>
                      ))}
                    </dl>
                  </Disclosure>
                )}
                {events.length > 0 && (
                  <a class="link" href={url(activity ? overview : { ...overview, panel: 'activity' })}>
                    {activity ? 'Overview' : 'Investigator activity'}
                  </a>
                )}
              </div>
            )}
          </section>
        )}
        {activity ? (
          <Activity {...{ events, route, audits }} />
        ) : (
          <>
            {r?.summary && (
              <section>
                <h2 class="kicker">Report</h2>
                <LongText text={r.summary} term={route.term} />
              </section>
            )}
            {notes.length > 0 && (
              <section>
                <h2 class="kicker">Notes</h2>
                {notes.map((note, i) => (
                  <p
                    class="mb-3 whitespace-pre-wrap leading-6"
                    data-match={i + 1 === Number(route.note) || undefined}
                  >
                    <Highlight text={note.progress} term={route.term} />
                  </p>
                ))}
              </section>
            )}
            <div class="grid items-start gap-9 lg:grid-cols-2 lg:gap-10 xl:gap-14">
              <section>
                <h2 class="list-title">
                  Trajectories <Count>{trajectories.length}</Count>
                </h2>
                {trajectories.map((t) => (
                  <a class="entry" href={url(toSource(t))}>
                    <span>
                      {t.title}
                      {t.audit?.trajectories.length > 1 && ' (branch ' + (t.branch + 1) + ')'}
                    </span>
                  </a>
                ))}
                {audits
                  .filter((a) => !a.trajectories.length)
                  .map((a) => (
                    <div class="space-y-2 border-b py-3">
                      <Status value={a.status} />
                      <p>{a.seed}</p>
                      {a.error && <p class="text-red-700">{a.error}</p>}
                    </div>
                  ))}
                {!trajectories.length && !audits.length && <Empty>No trajectories yet.</Empty>}
              </section>
              <section>
                <h2 class="list-title">
                  Behaviors <Count>{behaviors.length}</Count>
                </h2>
                {behaviors.map((b) => (
                  <a class="entry" href={url(toRevision(b, run))}>
                    {b.name}
                    {b.status !== 'archived' && <Status value={b.status} />}
                  </a>
                ))}
                {!behaviors.length && <Empty>No behaviors yet.</Empty>}
              </section>
            </div>
          </>
        )}
      </div>
    </div>
  )
}

function LongText({ text, term }) {
  const [full, set] = useState(false)
  return (
    <>
      <p
        class={cn(
          'whitespace-pre-wrap leading-6 text-zinc-700',
          !term && !full && (text.length > 350 || text.split('\n').length > 6) && 'line-clamp-6',
        )}
      >
        <Highlight text={text} term={term} />
      </p>
      {!term && (text.length > 350 || text.split('\n').length > 6) && (
        <button class="link mt-2" onClick={() => set(!full)}>
          {full ? 'Show less' : 'Read full report'}
        </button>
      )}
    </>
  )
}

function Activity({ events, route, audits }) {
  return (
    <section class="divide-y">
      {events.map(({ message: m }, i) => {
        const selected = i + 1 === Number(route.event)
        const tool = m.role === 'tool'
        let body = eventText(m)
        if (tool) {
          try {
            body = JSON.stringify(JSON.parse(body), null, 2)
          } catch {}
        }
        const linked = tool ? audits.filter((a) => a.request === i) : []
        return (
          <article
            key={i}
            data-match={selected || undefined}
            class={cn('py-4', selected && 'bg-teal-50 p-4')}
          >
            <h3 class="kicker text-zinc-700">{tool ? (m.function || 'Tool') + ' result' : 'Investigator'}</h3>
            {tool ? (
              <Disclosure title="Tool output" open={selected}>
                <Code value={body} />
              </Disclosure>
            ) : (
              <p class="whitespace-pre-wrap leading-6">
                <Highlight text={body} term={route.term} />
              </p>
            )}
            {m.tool_calls?.map((call) => (
              <Disclosure title={call.function} open={selected}>
                <Code value={call.arguments} />
              </Disclosure>
            ))}
            {linked
              .flatMap((a) => a.trajectories)
              .map((t) => (
                <a class="link mr-3 mt-2" href={url(toSource(t))}>
                  {branchName(t)} · {t.title}
                </a>
              ))}
          </article>
        )
      })}
    </section>
  )
}
