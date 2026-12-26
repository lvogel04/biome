import { render } from 'preact'
import { useEffect, useState } from 'preact/hooks'
import { prepare, scope } from './archive'
import { cn, url, SearchBox, Empty } from './ui'
import { Investigations } from './investigations'
import { Trajectories } from './trajectories'
import { Behaviors } from './behaviors'
import { BehavioralMap } from './embeddings'
import { Results } from './results'

const db = prepare(JSON.parse(document.getElementById('archive').textContent))
const pages = { runs: Investigations, trajectories: Trajectories, behaviors: Behaviors, map: BehavioralMap }

function readRoute() {
  const params = Object.fromEntries(new URLSearchParams(location.hash.slice(1)))
  if (params.view === 'embeddings') params.view = 'map'
  return params
}

function App() {
  const [route, setRoute] = useState(readRoute)
  const [search, setSearch] = useState(route.search || '')
  useEffect(() => {
    const change = () => {
      const next = readRoute()
      setRoute(next)
      setSearch(next.search || '')
    }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  function find(value) {
    setSearch(value)
    const hash = url({ ...route, search: value })
    if (!search && value) history.pushState(null, '', hash)
    else history.replaceState(null, '', hash)
  }
  const view = Object.hasOwn(pages, route.view) ? route.view : 'runs'
  const Page = pages[view]
  const onMap = view === 'map'
  const data = scope(db, route)
  const nav = [
    ['Investigations', { view: 'runs', id: data.run?.run_id }, !onMap],
    [
      'Behavioral map',
      onMap
        ? { view: 'map', target: route.target, id: route.id }
        : { view: 'map', target: data.run?.target_model },
      onMap,
    ],
  ]
  return (
    <div class="flex h-dvh flex-col">
      <header class="flex shrink-0 flex-wrap items-center gap-x-4 border-b px-4 sm:gap-x-8 sm:px-6">
        <a href="#view=runs" class="text-base font-bold sm:text-lg">
          BERTH
        </a>
        <nav aria-label="Archive" class="flex gap-3 text-xs min-[370px]:gap-4 min-[370px]:text-sm sm:gap-7">
          {nav.map(([label, destination, active]) => (
            <a
              href={url(destination)}
              aria-current={active && !search ? 'page' : undefined}
              class={cn(
                'flex h-14 items-center whitespace-nowrap border-b-2 border-transparent font-medium text-zinc-500 hover:text-zinc-900',
                active && !search && 'border-teal-700 text-teal-800',
              )}
            >
              {label}
            </a>
          ))}
        </nav>
        <SearchBox
          className="my-2 ml-auto w-full sm:w-48 md:w-56"
          value={search}
          set={find}
          placeholder="Search archive"
        />
      </header>
      <main class="flex flex-1">
        {search.trim() ? (
          <Results key={search.trim()} db={db} term={search.trim()} />
        ) : !db.runs.length && !db.trajectories.length ? (
          <Empty>
            No investigations yet. Run <code>berth run</code> to start one.
          </Empty>
        ) : (
          <Page
            key={view + (view === 'trajectories' || view === 'behaviors' ? data.run?.run_id : '')}
            db={db}
            route={route}
            data={data}
          />
        )}
      </main>
    </div>
  )
}

render(<App />, document.getElementById('app'))
