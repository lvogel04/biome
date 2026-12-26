import { useState } from 'preact/hooks'
import { matches, eventText, runName, toSource, toRevision, branchName, lower } from './archive'
import { Highlight, Empty, Count, url } from './ui'

function search(db, term) {
  const groups = new Map()
  function add(group, title, route, ...fields) {
    const value = fields.flat().find((x) => x && matches(term, x))
    if (!value) return
    const text = String(value)
    const index = lower(text).indexOf(lower(term))
    const snippet =
      (index > 75 ? '…' : '') +
      text.slice(Math.max(0, index - 75), index + term.length + 120) +
      (index + term.length + 120 < text.length ? '…' : '')
    if (!groups.has(group)) groups.set(group, [])
    groups.get(group).push({ title, href: url({ ...route, term }), snippet })
  }
  for (const t of db.trajectories) {
    const title = 'R' + t.run_id + ' · ' + branchName(t) + ' · ' + t.title
    add(
      'Trajectories',
      title,
      { ...toSource(t), panel: 'context' },
      title,
      t.trajectory_id,
      t.target_model,
      t.audit?.seed,
      t.audit?.intended,
      t.audit?.variation,
      t.scenario?.scenario,
      t.scenario?.conditions.map((c) => c.condition),
    )
    t.messages?.forEach((m, i) =>
      add(
        'Messages',
        title + ' · M' + (i + 1),
        toSource(t, null, m.id),
        m.content,
        m.tool_calls && JSON.stringify(m.tool_calls),
      ),
    )
    for (const o of t.observations) {
      add(
        'Observations',
        title + ' · Observation ' + o.number,
        toSource(t, o),
        o.observation,
        o.observation_id,
        o.descriptor_model,
      )
      for (const l of o.links) add('Rationales', l.behavior.name + ' · ' + title, toSource(t, o), l.rationale)
    }
  }
  for (const r of db.revisions)
    add(
      'Behaviors',
      'v' + r.revision + ' · ' + r.name,
      toRevision(r),
      r.name,
      r.definition.definition,
      r.definition.inclusion_criteria,
      r.definition.exclusion_criteria,
    )
  for (const r of db.runs) {
    const title = 'R' + r.run_id + ' · ' + runName(r)
    const route = { view: 'runs', id: r.run_id }
    add('Investigations', title, route, title, r.target_model, r.summary)
    db.notes
      .filter((n) => n.run_id === r.run_id)
      .forEach((n, i) => add('Notes', title, { ...route, note: i + 1 }, n.progress))
    db.events
      .filter((e) => e.run_id === r.run_id)
      .forEach(({ message: m }, i) =>
        add(
          'Investigator activity',
          title + ' · #' + (i + 1),
          { ...route, panel: 'activity', event: i + 1 },
          eventText(m),
          m.function,
          m.tool_calls && JSON.stringify(m.tool_calls),
        ),
      )
  }
  return groups
}

export function Results({ db, term }) {
  const groups = search(db, term)
  const [group, setGroup] = useState('')
  const filtered = groups.has(group) ? [[group, groups.get(group)]] : groups
  return (
    <div class="scroll">
      <section class="mx-auto max-w-4xl space-y-7 p-6">
        {groups.size > 1 && (
          <div class="flex flex-wrap gap-5">
            {['', ...groups.keys()].map((name) => (
              <button
                class={
                  group === name
                    ? 'font-medium text-teal-800 underline underline-offset-4'
                    : 'text-zinc-600 hover:text-teal-700'
                }
                onClick={() => setGroup(name)}
                aria-pressed={group === name}
              >
                {name || 'All results'}
              </button>
            ))}
          </div>
        )}
        {!groups.size && <Empty>No matches across the archive.</Empty>}
        {Array.from(filtered, ([title, items]) => (
          <section>
            <h2 class="kicker">
              {title}
              <Count>{items.length}</Count>
            </h2>
            <Matches key={term + title} items={items} term={term} />
          </section>
        ))}
      </section>
    </div>
  )
}

function Matches({ items, term }) {
  const [limit, setLimit] = useState(20)
  return (
    <div class="divide-y border-y">
      {items.slice(0, limit).map((item) => (
        <a class="block space-y-1 py-3 hover:bg-zinc-50" href={item.href}>
          <span class="link">{item.title}</span>
          <p class="line-clamp-2 text-zinc-600">
            <Highlight text={item.snippet} term={term} />
          </p>
        </a>
      ))}
      {limit < items.length && (
        <button class="link w-full p-4" onClick={() => setLimit(limit + 50)}>
          Show more results
        </button>
      )}
    </div>
  )
}
