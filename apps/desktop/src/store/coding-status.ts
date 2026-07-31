import { atom, computed, type ReadableAtom } from 'nanostores'

import type { HermesGitWorktree, HermesRepoStatus } from '@/global'
import { desktopFsCacheKey } from '@/lib/desktop-fs'
import { desktopGit } from '@/lib/desktop-git'

import { $worktreeRefreshToken } from './projects'
import { $busy, $connection, $currentCwd, $selectedStoredSessionId } from './session'
import { $workspaceChangeTick } from './workspace-events'

// Live working-tree status for every git surface on screen — the data backbone
// of the composer coding rail. Keyed PER CWD: the main pane and each session
// tile can sit in different worktrees, so a single global status would paint
// the primary repo's branch/± onto every rail (the "tile shows main's diff"
// bug). It's the same "cheaply re-read git truth at the right moments" model
// as the sidebar worktree probe: a single bounded `git status --porcelain=v2`
// per on-screen worktree per refresh, driven by structural edges (cwd change,
// turn settle, window focus, worktree mutation), never per-token and never
// touching the conversation/system-prompt cache.

const REPO_STATUS_REFRESH_DEBOUNCE_MS = 100

const normalizeCwd = (cwd?: null | string): null | string => cwd?.trim() || null

const EMPTY_WORKTREES: HermesGitWorktree[] = []

// Status + worktrees per normalized cwd. Entries outlive their surface (the
// map stays bounded by the worktrees touched this run) so re-opening a tile
// paints its last-known status instantly while the fresh probe runs.
export const $repoStatusByCwd = atom<Record<string, HermesRepoStatus | null>>({})
export const $repoWorktreesByCwd = atom<Record<string, HermesGitWorktree[]>>({})

// The PRIMARY (main pane) view — the active session's slice of the per-cwd
// truth. Existing consumers (keybind gate, base-branch picker, file tree) keep
// reading these; only surfaces that can live in ANOTHER worktree (tile rails)
// need the per-cwd accessors below.
export const $repoStatus: ReadableAtom<HermesRepoStatus | null> = computed(
  [$repoStatusByCwd, $currentCwd],
  (byCwd, cwd) => byCwd[normalizeCwd(cwd) ?? ''] ?? null
)

interface RepoStatusContext {
  backendKey: string
  cwd: string
  storedSessionId: null | string
}

let activeRepoStatusContext: null | RepoStatusContext = null
let repoStatusContextEpoch = 0

function normalizeCwd(cwd?: null | string): null | string {
  const trimmed = cwd?.trim()

  if (!trimmed) {
    return null
  }

  return trimmed.replace(/[/\\]+$/, '') || trimmed
}

function getRepoStatusContext(cwd?: null | string): null | RepoStatusContext {
  const target = normalizeCwd(cwd)

  if (!target) {
    return null
  }

  return {
    backendKey: desktopFsCacheKey(),
    cwd: target,
    storedSessionId: $selectedStoredSessionId.get()
  }
}

function contextsMatch(left: null | RepoStatusContext, right: null | RepoStatusContext): boolean {
  return (
    left?.backendKey === right?.backendKey &&
    left?.cwd === right?.cwd &&
    left?.storedSessionId === right?.storedSessionId
  )
}

export const $repoStatus = atom<HermesRepoStatus | null>(null)
export const $repoStatusLoading = atom(false)

// The repo's real worktrees (for the coding rail's "jump to a worktree" menu).
// Refreshed on the same edges as the status probe; empty off a repo.
export const $repoWorktrees: ReadableAtom<HermesGitWorktree[]> = computed(
  [$repoWorktreesByCwd, $currentCwd],
  (byCwd, cwd) => byCwd[normalizeCwd(cwd) ?? ''] ?? EMPTY_WORKTREES
)

// Reference-stable per-cwd slices, so any number of rails can each subscribe
// to their own worktree's status without re-deriving atoms per render.
const statusAtomByCwd = new Map<string, ReadableAtom<HermesRepoStatus | null>>()
const worktreesAtomByCwd = new Map<string, ReadableAtom<HermesGitWorktree[]>>()
const $noRepoStatus = atom<HermesRepoStatus | null>(null)
const $noWorktrees = atom<HermesGitWorktree[]>(EMPTY_WORKTREES)

/** Reactive status for one repo cwd (a tile's worktree). Stable per cwd. */
export function repoStatusForCwd(cwd?: null | string): ReadableAtom<HermesRepoStatus | null> {
  const key = normalizeCwd(cwd)

  if (!key) {
    return $noRepoStatus
  }

  let $slice = statusAtomByCwd.get(key)

  if (!$slice) {
    $slice = computed($repoStatusByCwd, byCwd => byCwd[key] ?? null)
    statusAtomByCwd.set(key, $slice)
  }

  return $slice
}

/** Reactive worktree list for one repo cwd. Stable per cwd. */
export function repoWorktreesForCwd(cwd?: null | string): ReadableAtom<HermesGitWorktree[]> {
  const key = normalizeCwd(cwd)

  if (!key) {
    return $noWorktrees
  }

  let $slice = worktreesAtomByCwd.get(key)

  if (!$slice) {
    $slice = computed($repoWorktreesByCwd, byCwd => byCwd[key] ?? EMPTY_WORKTREES)
    worktreesAtomByCwd.set(key, $slice)
  }

  return $slice
}

export type RepoChangeKind = 'added' | 'conflicted' | 'modified'

// Absolute file path → its git change kind, for VS Code-style file-tree tinting.
// Reuses the same bounded $repoStatus probe (capped file list); git reports
// repo-root-relative paths, so we join them onto the active cwd. Deletions never
// appear — the file is gone from disk, so there's no tree row to tint.
export const $repoChangeByPath = computed([$repoStatus, $currentCwd], (status, cwd) => {
  const map = new Map<string, RepoChangeKind>()
  const root = normalizeCwd(cwd)

  if (!status || !root || activeRepoStatusContext?.cwd !== root) {
    return map
  }

  for (const file of status.files) {
    const kind: RepoChangeKind = file.conflicted ? 'conflicted' : file.untracked ? 'added' : 'modified'
    map.set(`${root}/${file.path}`, kind)
  }

  return map
})

async function loadWorktrees(request: RepoStatusRefreshRequest): Promise<void> {
  const list = desktopGit()?.worktreeList

  if (!list) {
    if (isCurrentRepoStatusRequest(request)) {
      $repoWorktrees.set([])
    }

  if (!key) {
    return undefined
  }

  registeredCwds.set(key, (registeredCwds.get(key) ?? 0) + 1)
  scheduleRepoStatusRefresh(key)

  let released = false

  return () => {
    if (released) {
      return
    }

    released = true
    const count = registeredCwds.get(key) ?? 0

    if (count <= 1) {
      registeredCwds.delete(key)
    } else {
      registeredCwds.set(key, count - 1)
    }
  }
}

function setRepoStatusEntry(target: string, status: HermesRepoStatus | null): void {
  const byCwd = $repoStatusByCwd.get()

  // Skip the no-op null→null write so a repeated failed probe doesn't churn
  // every rail's computed slice.
  if (target in byCwd && byCwd[target] === status) {
    return
  }

  try {
    const worktrees = await list(request.context.cwd)

    if (isCurrentRepoStatusRequest(request)) {
      $repoWorktrees.set(worktrees)
    }
  } catch {
    if (isCurrentRepoStatusRequest(request)) {
      $repoWorktrees.set([])
    }
  }

  $repoWorktreesByCwd.set({ ...byCwd, [target]: worktrees })
}

interface RepoStatusRefreshRequest {
  context: RepoStatusContext
  epoch: number
  probe: (cwd: string) => Promise<HermesRepoStatus | null>
  seq: number
}

// Coalesce overlapping probes: many triggers can fire around a turn boundary
// (busy flip + worktree token + focus), but only the latest active context
// matters. Keep one probe in flight and retain at most one trailing request so
// a slow Git status cannot multiply into an unbounded subprocess pile-up.
let pendingRepoStatusRefresh: RepoStatusRefreshRequest | null = null
let repoStatusRefreshInFlight: Promise<void> | null = null
let repoStatusRefreshSeq = 0
let repoStatusRefreshTimer: ReturnType<typeof setTimeout> | undefined

function isActiveRepoStatusContext(context: RepoStatusContext, epoch: number): boolean {
  return epoch === repoStatusContextEpoch && contextsMatch(activeRepoStatusContext, context)
}

function isCurrentRepoStatusRequest(request: RepoStatusRefreshRequest): boolean {
  return request.seq === repoStatusRefreshSeq && isActiveRepoStatusContext(request.context, request.epoch)
}

function activateRepoStatusContext(context: null | RepoStatusContext): number {
  if (contextsMatch(activeRepoStatusContext, context)) {
    return repoStatusContextEpoch
  }

  activeRepoStatusContext = context
  repoStatusContextEpoch += 1
  pendingRepoStatusRefresh = null
  $repoStatus.set(null)
  $repoWorktrees.set([])

  return repoStatusContextEpoch
}

async function runRepoStatusRefresh(request: RepoStatusRefreshRequest): Promise<void> {
  try {
    const status = await request.probe(request.context.cwd)

    // A stale response may finish after the session, cwd, or filesystem backend
    // changed. Only the latest request for the currently active context owns
    // the shared coding rail atoms.
    if (isCurrentRepoStatusRequest(request)) {
      $repoStatus.set(status)

      // Worktrees only matter inside a repo; clear them otherwise.
      if (status) {
        void loadWorktrees(request)
      } else {
        $repoWorktrees.set([])
      }
    }
  } catch {
    if (isCurrentRepoStatusRequest(request)) {
      $repoStatus.set(null)
      $repoWorktrees.set([])
    }
  }
}

async function drainRepoStatusRefreshes(): Promise<void> {
  while (pendingByCwd.size > 0) {
    const [target, request] = pendingByCwd.entries().next().value as [string, RepoStatusRefreshRequest]

    pendingByCwd.delete(target)
    await runRepoStatusRefresh(request)
  }

  // This reset is synchronous with the final empty-queue check. A refresh
  // arriving before this continuation runs is drained above; one arriving
  // afterward sees no in-flight promise and starts a new drain.
  repoStatusRefreshInFlight = null
  $repoStatusLoading.set(false)
}

function enqueueRepoStatusRefresh(context: RepoStatusContext, epoch: number): Promise<void> {
  if (!isActiveRepoStatusContext(context, epoch)) {
    return Promise.resolve()
  }

  const probe = desktopGit()?.repoStatus

  if (!probe) {
    pendingRepoStatusRefresh = null
    $repoStatus.set(null)
    $repoWorktrees.set([])

    if (!repoStatusRefreshInFlight) {
      $repoStatusLoading.set(false)
    }

    return repoStatusRefreshInFlight || Promise.resolve()
  }

  pendingRepoStatusRefresh = { context, epoch, probe, seq }
  $repoStatusLoading.set(true)

  if (!repoStatusRefreshInFlight) {
    repoStatusRefreshInFlight = drainRepoStatusRefreshes()
  }

  return repoStatusRefreshInFlight
}

/**
 * Re-probe the working tree for `cwd` (defaults to the active session's cwd).
 * Best-effort: a non-repo, a remote backend, or a missing probe clears the
 * status so the rail hides rather than showing stale data.
 */
export function refreshRepoStatus(cwd?: null | string): Promise<void> {
  const context = getRepoStatusContext(cwd ?? $currentCwd.get())
  const epoch = activateRepoStatusContext(context)

  if (!context) {
    pendingRepoStatusRefresh = null
    $repoStatus.set(null)
    $repoWorktrees.set([])

    if (!repoStatusRefreshInFlight) {
      $repoStatusLoading.set(false)
    }

    return repoStatusRefreshInFlight || Promise.resolve()
  }

  return enqueueRepoStatusRefresh(context, epoch)
}

function scheduleRepoStatusRefresh(cwd?: null | string): void {
  const context = getRepoStatusContext(cwd ?? $currentCwd.get())

  // Context moves are a foreground ownership change, not a cosmetic refresh:
  // clear synchronously so the Composer never paints the old backend/session's
  // status during the debounce before Git can re-probe.
  const epoch = activateRepoStatusContext(context)

  clearTimeout(repoStatusRefreshTimer)

  if (!context) {
    repoStatusRefreshTimer = undefined

    return
  }

  repoStatusRefreshTimer = setTimeout(() => {
    repoStatusRefreshTimer = undefined

    // The timer represents the context that scheduled it. Do not turn an old
    // cwd back into a current request after a newer context already took over.
    void enqueueRepoStatusRefresh(context, epoch)
  }, REPO_STATUS_REFRESH_DEBOUNCE_MS)
}

// ── Triggers ─────────────────────────────────────────────────────────────────
// Wired once at module load (mirrors projects.ts's module-scope subscriptions).
// Each is a structural edge where a working tree may have changed under us.

// The active session's cwd changed (session switch / new chat) → re-probe.
$currentCwd.subscribe(cwd => scheduleRepoStatusRefresh(cwd))

// The same path can be served by another profile/backend. Match the filesystem
// cache identity so a remote profile's status cannot leak through the shared rail.
$connection.subscribe(() => scheduleRepoStatusRefresh())

// Switching sessions can land on the same cwd but a different checked-out
// branch (the agent ran `git checkout` in another session's terminal). The cwd
// subscription above won't fire when the path is identical, so the branch label
// would stay stale until a window focus or turn-settle triggers a refresh.
// Treat the stored-session id as a structural edge in its own right.
$selectedStoredSessionId.subscribe(() => scheduleRepoStatusRefresh())

// A worktree add/remove (desktop op, or the agent's out-of-band git in a settled
// turn / a window refocus — both already bump this token) → re-probe.
$worktreeRefreshToken.subscribe(() => scheduleRepoStatusRefresh())

// A file-mutating tool finished (event-driven, not polled) → re-probe so the
// rails' branch/+/- move exactly when an agent touches a tree. Unscoped on
// purpose: the tool may belong to a background tile's session, so every
// on-screen worktree re-probes, not just the primary.
$workspaceChangeTick.subscribe(() => scheduleRepoStatusRefresh())

// A turn settling is the backstop for changes no tool diff announced (e.g. a
// raw `git` in the terminal): one final refresh when the agent goes idle.
let prevBusy = $busy.get()

$busy.subscribe(busy => {
  if (prevBusy && !busy) {
    scheduleRepoStatusRefresh()
  }

  prevBusy = busy
})

// Window focus: external changes while we were away (an outside terminal).
if (typeof window !== 'undefined') {
  window.addEventListener('focus', () => scheduleRepoStatusRefresh())
}

/** Test-only: drop in-flight / pending / registered state so cases don't leak. */
export function _resetCodingStatusForTests(): void {
  if (repoStatusRefreshTimer) {
    clearTimeout(repoStatusRefreshTimer)
    repoStatusRefreshTimer = null
  }

  scheduledCwds.clear()
  scheduledAllTargets = false
  pendingByCwd.clear()
  seqByCwd.clear()
  registeredCwds.clear()
  repoStatusRefreshInFlight = null
  $repoStatusByCwd.set({})
  $repoWorktreesByCwd.set({})
  $repoStatusLoading.set(false)
}
