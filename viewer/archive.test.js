import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mapSelection, prepare, scope, toPoint, toSource } from './src/archive.js'

function archive() {
  // Two investigations share a target. A fourth run has no observations yet.
  const runs = ['one/qwen', 'one/qwen', 'two/qwen', 'other/empty'].map((target_model, i) => ({
    run_id: i + 1,
    target_model,
  }))
  const trajectories = runs.slice(0, 3).map((r) => ({ ...r, trajectory_id: 't' + r.run_id }))
  const observations = trajectories.map((t) => ({ trajectory_id: t.trajectory_id, observation_id: t.run_id }))
  const embeddings = observations.map((o) => ({
    ...o,
    embedding_id: o.observation_id,
    embedding_model: 'encoder',
    dimensions: 384,
  }))
  embeddings.push(
    { ...embeddings[0], embedding_id: 4, dimensions: 512 },
    { ...embeddings[0], embedding_id: 5, embedding_model: 'different' },
  )
  return prepare({ runs, trajectories, observations, embeddings, audits: [], links: [], revisions: [] })
}

test('a behavioral map spans runs while keeping targets and vector spaces separate', () => {
  const db = archive()
  const map = mapSelection(db, { run: '1', target: 'one/qwen' })
  assert.deepEqual(map.targets, ['one/qwen', 'two/qwen'])
  assert.deepEqual(
    map.points.map((p) => p.embedding_id),
    [1, 2],
  )
  assert.equal(map.spaces.length, 3)
  assert.deepEqual(
    mapSelection(db, { target: 'two/qwen' }).points.map((p) => p.embedding_id),
    [3],
  )
})

test('map links select the point and evidence links select its investigation', () => {
  const db = archive()
  const point = db.embedding.get(2)
  const route = toPoint(point)
  assert.equal(route.run, undefined)
  assert.equal(mapSelection(db, route).current, point)
  const source = toSource(point.source.trajectory, point.source)
  const data = scope(db, source)
  assert.equal(data.run.run_id, 2)
  assert.deepEqual(data.trajectories, [point.source.trajectory])
})
