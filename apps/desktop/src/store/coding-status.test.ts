import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesGitWorktree, HermesRepoStatus } from '@/global'

import { $repoChangeByPath, $repoStatus, $repoStatusLoading, $repoWorktrees, refreshRepoStatus } from './coding-status'
import { $connection, $currentCwd, $selectedStoredSessionId } from './session'

const sampleStatus: HermesRepoStatus = {
  branch: 'feature/login',
  defaultBranch: 'main',
  detached: false,
  ahead: 1,
  behind: 0,
  staged: 1,
  unstaged: 2,
  untracked: 0,
  conflicted: 0,
  changed: 3,
  added: 12,
  removed: 4,
  files: []
}

const otherStatus: HermesRepoStatus = {
  ...sampleStatus,
  branch: 'bb/other-worktree',
  added: 3,
  removed: 1,
  changed: 1,
  staged: 0,
  unstaged: 1
}

function stubProbe(impl: (cwd: string) => Promise<HermesRepoStatus | null>) {
  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = { git: { repoStatus: impl } }
}

describe('refreshRepoStatus', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    $connection.set(null)
    $repoStatus.set(null)
    $repoWorktrees.set([])
    $currentCwd.set('')
    $selectedStoredSessionId.set(null)
    // Drain the cwd/session subscribe side-effects the sets above kick off.
    vi.advanceTimersByTime(200)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    _resetCodingStatusForTests()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.clearAllTimers()
    vi.useRealTimers()
    $connection.set(null)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('populates the per-cwd cache and the primary computed for that cwd', async () => {
    stubProbe(async () => sampleStatus)
    $currentCwd.set('/repo')
    await refreshRepoStatus('/repo')
    expect(repoStatusForCwd('/repo').get()).toEqual(sampleStatus)
    expect($repoStatus.get()).toEqual(sampleStatus)
  })

  it('falls back to the active session cwd when none is passed', async () => {
    const probe = vi.fn(async () => sampleStatus)
    stubProbe(probe)
    $currentCwd.set('/active/repo')
    await refreshRepoStatus()
    expect(probe).toHaveBeenCalledWith('/active/repo')
    expect($repoStatus.get()).toEqual(sampleStatus)
  })

  it('leaves the cache alone (primary reads null) when there is no cwd', async () => {
    stubProbe(async () => sampleStatus)
    $currentCwd.set('/repo')
    await refreshRepoStatus('/repo')
    expect($repoStatus.get()).toEqual(sampleStatus)

    // Blank target is a no-op: other worktrees' cached truth must stay put.
    await refreshRepoStatus('   ')
    expect(repoStatusForCwd('/repo').get()).toEqual(sampleStatus)
    $currentCwd.set('')
    expect($repoStatus.get()).toBeNull()
  })

  it('clears every cached status when the probe is unavailable (remote backend)', async () => {
    $currentCwd.set('/repo')
    $repoStatusByCwd.set({ '/repo': sampleStatus, '/other': otherStatus })
    await refreshRepoStatus('/repo')
    expect($repoStatusByCwd.get()).toEqual({})
    expect($repoStatus.get()).toBeNull()
  })

  it('clears only the failing cwd when the probe throws', async () => {
    stubProbe(async cwd => {
      if (cwd === '/bad') {
        throw new Error('not a repo')
      }

      return sampleStatus
    })
    $currentCwd.set('/bad')
    $repoStatusByCwd.set({ '/bad': otherStatus, '/good': sampleStatus })
    await refreshRepoStatus('/bad')
    expect(repoStatusForCwd('/bad').get()).toBeNull()
    expect(repoStatusForCwd('/good').get()).toEqual(sampleStatus)
    expect($repoStatus.get()).toBeNull()
  })

  it('clears status, worktrees, and changed-path tints immediately when the cwd changes', () => {
    const status = {
      ...sampleStatus,
      branch: 'feature/a',
      files: [{ conflicted: false, path: 'src/a.ts', staged: false, unstaged: true, untracked: false }]
    }

    const worktrees: HermesGitWorktree[] = [
      { branch: 'feature/a', detached: false, isMain: true, locked: false, path: '/repo-a' }
    ]

    // Explicit probe (not the debounced cwd edge) so the hang is fully under
    // our control — same race window the coding rail used to hit after a
    // session switch mid-probe.
    const inflight = refreshRepoStatus('/repo-a')
    $currentCwd.set('/repo-a')
    $repoStatus.set(status)
    $repoWorktrees.set(worktrees)

    expect($repoChangeByPath.get().get('/repo-a/src/a.ts')).toBe('modified')

    $currentCwd.set('/repo-b')

    // Primary follows the NEW cwd (empty). The old worktree may still cache the
    // late result under its own key — that's what lets a tile rail paint
    // instantly — but it must not leak onto the main rail via $repoStatus.
    expect($repoStatus.get()).toBeNull()
    expect($repoWorktrees.get()).toEqual([])
    expect($repoChangeByPath.get()).toEqual(new Map())
  })

  it('drops a status result that resolves after its cwd becomes inactive', async () => {
    let resolveStatus: (status: HermesRepoStatus | null) => void = () => undefined

    const status = new Promise<HermesRepoStatus | null>(resolve => {
      resolveStatus = resolve
    })

    const worktreeList = vi.fn()

    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
      git: { repoStatus: vi.fn(() => status), worktreeList }
    }
    $currentCwd.set('/repo-a')
    const first = refreshRepoStatus('/repo-a')
    $currentCwd.set('/repo-b')

    resolveStatus({ ...sampleStatus, branch: 'feature/a' })
    await first

    expect($repoStatus.get()).toBeNull()
    expect($repoWorktrees.get()).toEqual([])
    expect(worktreeList).not.toHaveBeenCalled()
  })

  it('drops a worktree result that resolves after its cwd becomes inactive', async () => {
    let resolveWorktrees: (worktrees: HermesGitWorktree[]) => void = () => undefined

    const worktrees = new Promise<HermesGitWorktree[]>(resolve => {
      resolveWorktrees = resolve
    })

    const worktreeList = vi.fn(() => worktrees)

    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
      git: { repoStatus: vi.fn(async () => ({ ...sampleStatus, branch: 'feature/a' })), worktreeList }
    }
    $currentCwd.set('/repo-a')
    const first = refreshRepoStatus('/repo-a')

    await Promise.resolve()
    await Promise.resolve()
    expect(worktreeList).toHaveBeenCalledWith('/repo-a')

    $currentCwd.set('/repo-b')
    resolveWorktrees([{ branch: 'feature/a', detached: false, isMain: true, locked: false, path: '/repo-a' }])
    await first
    await Promise.resolve()

    expect($repoStatus.get()).toBeNull()
    expect($repoWorktrees.get()).toEqual([])
  })

  it('clears immediately when backend identity changes at the same cwd', () => {
    $currentCwd.set('/workspace')
    $connection.set({ baseUrl: 'http://profile-a.test', mode: 'local', profile: 'profile-a' } as never)
    $repoStatus.set({ ...sampleStatus, branch: 'feature/a' })
    $repoWorktrees.set([{ branch: 'feature/a', detached: false, isMain: true, locked: false, path: '/workspace' }])

    $connection.set({ baseUrl: 'http://profile-b.test', mode: 'local', profile: 'profile-b' } as never)

    expect($repoStatus.get()).toBeNull()
    expect($repoWorktrees.get()).toEqual([])
  })

  it('retains a published row during a same-context refresh', async () => {
    let resolveRefresh: (status: HermesRepoStatus | null) => void = () => undefined

    const refresh = new Promise<HermesRepoStatus | null>(resolve => {
      resolveRefresh = resolve
    })

    stubProbe(vi.fn(() => refresh))
    $currentCwd.set('/repo')
    $repoStatus.set({ ...sampleStatus, branch: 'feature/a' })

    const next = refreshRepoStatus('/repo')

    expect($repoStatus.get()).toMatchObject({ branch: 'feature/a' })

    resolveRefresh({ ...sampleStatus, branch: 'feature/b' })
    await next

    expect($repoStatus.get()).toMatchObject({ branch: 'feature/b' })
  })

  it('clears immediately when the stored session changes at the same cwd', () => {
    $currentCwd.set('/repo')
    $selectedStoredSessionId.set('session-a')
    $repoStatus.set({ ...sampleStatus, branch: 'feature/a' })
    $repoWorktrees.set([{ branch: 'feature/a', detached: false, isMain: true, locked: false, path: '/repo' }])

    $selectedStoredSessionId.set('session-b')

    expect($repoStatus.get()).toBeNull()
    expect($repoWorktrees.get()).toEqual([])
  })

  it('keeps independent statuses for two live worktrees', async () => {
    stubProbe(async cwd => (cwd === '/repo-a' ? sampleStatus : otherStatus))
    await refreshRepoStatus('/repo-a')
    await refreshRepoStatus('/repo-b')
    expect(repoStatusForCwd('/repo-a').get()).toEqual(sampleStatus)
    expect(repoStatusForCwd('/repo-b').get()).toEqual(otherStatus)

    $currentCwd.set('/repo-a')
    expect($repoStatus.get()).toEqual(sampleStatus)
    $currentCwd.set('/repo-b')
    expect($repoStatus.get()).toEqual(otherStatus)
  })

  it('runs one probe at a time and coalesces overlap into one trailing refresh per drain', async () => {
    const resolvers: Array<(status: HermesRepoStatus | null) => void> = []
    const calls: string[] = []
    let active = 0
    let maxActive = 0

    stubProbe(
      cwd =>
        new Promise(resolve => {
          calls.push(cwd)
          active++
          maxActive = Math.max(maxActive, active)
          resolvers.push(status => {
            active--
            resolve(status)
          })
        })
    )

    $currentCwd.set('/repo-c')
    const first = refreshRepoStatus('/repo-a')
    const second = refreshRepoStatus('/repo-b')
    const third = refreshRepoStatus('/repo-c')


    expect(calls).toEqual(['/repo-a'])
    expect(maxActive).toBe(1)
    expect($repoStatusLoading.get()).toBe(true)

    resolvers.shift()?.(sampleStatus)
    await Promise.resolve()
    await Promise.resolve()

    expect(maxActive).toBe(1)
    expect(calls.length).toBe(2)

    resolvers.shift()?.(otherStatus)
    await Promise.resolve()
    await Promise.resolve()
    resolvers.shift()?.(sampleStatus)
    await Promise.all([first, second, third])

    expect(maxActive).toBe(1)
    expect(calls).toEqual(['/repo-a', '/repo-b', '/repo-c'])
    expect(repoStatusForCwd('/repo-a').get()).toEqual(sampleStatus)
    expect(repoStatusForCwd('/repo-b').get()).toEqual(otherStatus)
    expect(repoStatusForCwd('/repo-c').get()).toEqual(sampleStatus)
    expect($repoStatus.get()).toEqual(sampleStatus)
    expect($repoStatusLoading.get()).toBe(false)
  })

  it('ignores an A debounce callback that runs after B takes ownership', async () => {
    const probe = vi.fn(async cwd => ({ ...sampleStatus, branch: cwd === '/repo-b' ? 'feature/b' : 'feature/a' }))

    stubProbe(probe)
    vi.clearAllTimers()
    vi.stubGlobal('clearTimeout', () => undefined)

    $currentCwd.set('/repo-a')
    $currentCwd.set('/repo-b')
    vi.advanceTimersByTime(100)
    await vi.runAllTicks()

    expect(probe).toHaveBeenCalledOnce()
    expect(probe).toHaveBeenCalledWith('/repo-b')
    expect($repoStatus.get()).toMatchObject({ branch: 'feature/b' })
  })

  it('refreshes when the stored session id changes even if the cwd is unchanged', async () => {
    const probe = vi.fn(async () => sampleStatus)
    stubProbe(probe)

    $currentCwd.set('/repo')
    $selectedStoredSessionId.set('session-a')
    // The cwd subscription fires on the set above; drain the debounced refresh.
    vi.advanceTimersByTime(200)
    await vi.runAllTicks()

    probe.mockClear()

    // Switch to a different session in the SAME repo dir. The cwd atom value is
    // identical, so its subscription would not re-fire — but the stored-session
    // id did change, which must still trigger a probe so the branch label
    // tracks the new session's checked-out branch.
    $selectedStoredSessionId.set('session-b')
    vi.advanceTimersByTime(200)
    await vi.runAllTicks()

    expect(probe).toHaveBeenCalledWith('/repo')
  })

  it('registerRepoStatusCwd keeps that worktree in unscoped refreshes', async () => {
    const probe = vi.fn(async cwd => (cwd === '/tile' ? otherStatus : sampleStatus))
    stubProbe(probe)

    $currentCwd.set('/main')
    const release = registerRepoStatusCwd('/tile')
    // Drain the register kick + cwd edge so the assert only covers the
    // unscoped fan-out.
    vi.advanceTimersByTime(200)
    await refreshAllRepoStatuses()
    probe.mockClear()

    // Unscoped fan-out: every registered worktree + primary, not main only.
    await refreshAllRepoStatuses()

    const probed = [...new Set(probe.mock.calls.map(call => call[0]))].sort()
    expect(probed).toEqual(['/main', '/tile'])
    expect(repoStatusForCwd('/tile').get()).toEqual(otherStatus)
    expect(repoStatusForCwd('/main').get()).toEqual(sampleStatus)

    release?.()
  })
})
