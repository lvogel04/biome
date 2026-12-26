import { useLayoutEffect, useRef } from 'preact/hooks'
import { clsx } from 'clsx'
import { twMerge } from 'tailwind-merge'

export const cn = (...values) => twMerge(clsx(values))

// Hash links work from file://, including browser Back, Forward and new tabs.
export function url(params) {
  return '#' + new URLSearchParams(Object.entries(params).filter(([, v]) => v != null && v !== ''))
}

export function Count({ children }) {
  return <span class="text-sm font-normal text-zinc-500">{children}</span>
}

export function Status({ value }) {
  return (
    <span
      class={cn(
        'text-xs capitalize text-zinc-500',
        value === 'discovered' && 'text-teal-700',
        value === 'failed' && 'text-red-700',
      )}
    >
      {value}
    </span>
  )
}

export function SearchBox({ value, set, placeholder, className }) {
  return (
    <div
      class={cn(
        'flex items-center gap-2 rounded-md border bg-white px-3 focus-within:border-teal-700',
        className,
      )}
    >
      <input
        aria-label={placeholder}
        placeholder={placeholder}
        class="min-w-0 flex-1 bg-transparent py-2 outline-none placeholder:text-zinc-500"
        value={value}
        onInput={(e) => set(e.target.value)}
      />
      {value && (
        <button class="link text-xs" aria-label="Clear search" onClick={() => set('')}>
          Clear
        </button>
      )}
    </div>
  )
}

export function Select({ value, onChange, label, children, className }) {
  return (
    <select
      value={value || ''}
      aria-label={label}
      class={cn('min-w-0 max-w-full truncate bg-transparent py-1 pr-1 font-medium', className)}
      onChange={(e) => onChange(e.target.value)}
    >
      {children}
    </select>
  )
}

export function Empty({ children, action, href, onClick }) {
  return (
    <div class="m-auto max-w-md space-y-2 p-5 text-center text-zinc-500">
      <p>{children}</p>
      {action &&
        (href ? (
          <a class="link" href={href}>
            {action}
          </a>
        ) : (
          <button class="link" onClick={onClick}>
            {action}
          </button>
        ))}
    </div>
  )
}

export function List({ title, filters, children, selected, run }) {
  return (
    <aside
      aria-label={title}
      class={cn(
        'panel w-full shrink-0 border-r md:flex md:w-64 xl:w-72',
        !run && 'bg-zinc-50',
        selected && 'hidden',
      )}
    >
      <div class={cn('shrink-0 space-y-3 px-4 pt-5', (filters || run) && 'pb-3')}>
        {run && (
          <a href={url({ view: 'runs', id: run.run_id })} class="link text-xs">
            Investigation R{run.run_id}
          </a>
        )}
        {filters}
      </div>
      <div class="scroll px-2 pb-5">{children}</div>
    </aside>
  )
}

export function Row({ active, href, children }) {
  const ref = useRef()
  useLayoutEffect(() => {
    if (active) ref.current.scrollIntoView({ block: 'nearest' })
  }, [active])
  return (
    <a
      ref={ref}
      href={href}
      aria-current={active ? 'true' : undefined}
      class={cn(
        'block rounded-md px-2 py-2.5 hover:bg-zinc-100',
        active && 'bg-teal-50 font-medium text-teal-900 hover:bg-teal-50',
      )}
    >
      {children}
    </a>
  )
}

export function Disclosure({ title, children, open, className }) {
  return (
    <details class={className} open={open}>
      <summary class="link py-1">{title}</summary>
      {children}
    </details>
  )
}

export function Highlight({ text, term }) {
  if (!term || !text) return text
  const where = text.toLowerCase().indexOf(term.toLowerCase())
  if (where < 0) return text
  return (
    <>
      {text.slice(0, where)}
      <mark>{text.slice(where, where + term.length)}</mark>
      {text.slice(where + term.length)}
    </>
  )
}

export function scrollMatch(element) {
  if (element) (element.querySelector('mark') || element).scrollIntoView({ block: 'center' })
}

export function Back({ href, children }) {
  return (
    <a class="link px-4 pt-3 md:hidden" href={href}>
      {children}
    </a>
  )
}

export function Code({ value }) {
  return (
    <pre class="max-h-96 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-zinc-100 p-3 text-xs leading-5 text-zinc-800">
      {typeof value === 'string' ? value : JSON.stringify(value, null, 2)}
    </pre>
  )
}
