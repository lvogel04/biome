export const lower = (value) => String(value ?? '').toLowerCase()
export const matches = (term, ...fields) => fields.some((x) => lower(x).includes(lower(term.trim())))
export const shortModel = (model) => model?.split('/').at(-1)
export const plural = (n, word) => n + ' ' + word + (n === 1 ? '' : 's')
export const runName = (r) => r.settings?.objective || shortModel(r.target_model)

function title(t) {
  const label = String(t.audit?.label ?? '')
  if (label && /[a-z]/i.test(label) && !/^[a-f0-9-]{30,}$/i.test(label)) {
    return (label[0].toUpperCase() + label.slice(1).replaceAll('_', ' ')).replace(/\bai\b/gi, 'AI')
  }
  const text = t.scenario?.scenario || t.audit?.seed || t.trajectory_id
  return text.length > 90 ? text.slice(0, 87) + '…' : text
}

export function prepare(data) {
  const index = (items, key) => new Map(items.map((x) => [x[key], x]))
  const audit = index(data.audits, 'seed_id')
  const trajectory = index(data.trajectories, 'trajectory_id')
  const observation = index(data.observations, 'observation_id')
  const revision = index(data.revisions, 'revision')
  for (const a of data.audits) a.trajectories = []
  for (const t of data.trajectories) {
    t.audit = audit.get(t.seed_id)
    t.audit?.trajectories.push(t)
    t.title = title(t)
    t.observations = []
  }
  for (const o of data.observations) {
    o.trajectory = trajectory.get(o.trajectory_id)
    o.trajectory.observations.push(o)
    o.number = o.trajectory.observations.length
    o.links = []
    o.embeddings = []
  }
  for (const r of data.revisions) r.links = []
  for (const l of data.links) {
    const link = { ...l, behavior: revision.get(l.revision), source: observation.get(l.observation_id) }
    link.behavior.links.push(link)
    link.source.links.push(link)
  }
  for (const e of data.embeddings) {
    e.source = observation.get(e.observation_id)
    e.source.embeddings.push(e)
    e.space = JSON.stringify([e.source.trajectory.target_model, e.embedding_model, e.dimensions])
  }
  return { ...data, revision, trajectory, embedding: index(data.embeddings, 'embedding_id') }
}

// Detail links from search and the map open inside the source investigation.
export function scope(db, route) {
  const point = db.embedding.get(Number(route.id))
  const source = route.view === 'trajectories' ? db.trajectory.get(route.id) : null
  const revision = route.view === 'behaviors' ? db.revision.get(Number(route.id)) : null
  let id = Number(route.view === 'runs' ? route.id : route.run)
  if (route.view === 'map') {
    id = point?.source.trajectory.run_id ?? db.runs.find((r) => r.target_model === route.target)?.run_id
  }
  if (source) id = source.run_id
  if (revision && !related(revision, id)) id = revision.run_id
  const run =
    db.runs.find((r) => r.run_id === id) || db.runs.find((r) => r.run_id === db.initialRun) || db.runs[0]
  return {
    run,
    trajectories: db.trajectories.filter((t) => t.run_id === (source || run)?.run_id),
    revisions: db.revisions.filter((r) => related(r, run?.run_id)),
  }
}

export function toSource(t, observation, message) {
  return {
    view: 'trajectories',
    id: t.trajectory_id,
    run: t.run_id,
    obs: observation?.observation_id,
    message,
  }
}
export function toPoint(e) {
  return { view: 'map', id: e.embedding_id }
}
export function toRevision(r, run = r.run_id) {
  return { view: 'behaviors', id: r.revision, run }
}

// A target's map spans every investigation. Incompatible vector spaces stay separate.
export function mapSelection(db, route) {
  const targets = [...new Set(db.embeddings.map((e) => e.source.trajectory.target_model))]
  const selected = db.embedding.get(Number(route.id))
  const target =
    selected?.source.trajectory.target_model ?? (targets.includes(route.target) ? route.target : targets[0])
  const entries = db.embeddings.filter((e) => e.source.trajectory.target_model === target)
  const current = selected || entries[0]
  const spaces = [...new Map(entries.map((e) => [e.space, e])).values()]
  return { targets, target, current, spaces, points: entries.filter((e) => e.space === current.space) }
}

export function eventText(message) {
  const body = message.content
  return Array.isArray(body)
    ? body
        .map((part) => part.text || part.reasoning || '')
        .filter(Boolean)
        .join('\n')
    : body || ''
}

export function branchName(t) {
  const branch = t.audit?.trajectories.length > 1 ? ' / Branch ' + (t.branch + 1) : ''
  return (t.seed_id ? 'A' + t.seed_id : t.trajectory_id) + branch
}

export function trajectoryMatches(t, term) {
  return (
    !term ||
    matches(
      term,
      t.title,
      t.trajectory_id,
      t.target_model,
      branchName(t),
      t.audit?.seed,
      t.audit?.variation,
      t.audit?.intended,
      t.scenario?.scenario,
      t.scenario?.conditions.map((c) => c.condition),
    ) ||
    t.observations.some((o) => observationMatches(o, term)) ||
    t.messages?.some((m) => matches(term, m.content, m.tool_calls && JSON.stringify(m.tool_calls)))
  )
}

export function observationMatches(o, term) {
  return (
    matches(term, o.observation_id, o.observation, o.descriptor_model) ||
    o.links.some((l) => matches(term, l.behavior.name, l.rationale))
  )
}

export function behaviorMatches(r, term) {
  return (
    !term ||
    matches(
      term,
      'v' + r.revision,
      r.status,
      r.behavior_id,
      r.name,
      r.definition.definition,
      r.definition.inclusion_criteria,
      r.definition.exclusion_criteria,
    ) ||
    r.links.some((l) => matches(term, l.source.observation, l.rationale))
  )
}

export function related(revision, run) {
  return (
    revision.run_id === run ||
    revision.links.some((l) => l.run_id === run || l.source.trajectory.run_id === run)
  )
}

// Rows are ordered newest-first in the archive.
export function latest(revisions) {
  const seen = new Set()
  return revisions.filter((r) => {
    if (seen.has(r.behavior_id)) return false
    seen.add(r.behavior_id)
    return true
  })
}
