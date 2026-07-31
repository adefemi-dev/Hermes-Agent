import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $repoStatusByCwd,
  $repoWorktreesByCwd,
  _resetCodingStatusForTests
} from '@/store/coding-status'

import { CodingStatusRow } from './coding-row'

const repoPath = '/repo/.worktrees/example'

const repoStatus = {
  added: 0,
  ahead: 0,
  behind: 0,
  branch: 'fix/example',
  changed: 0,
  conflicted: 0,
  defaultBranch: 'main',
  detached: false,
  files: [],
  removed: 0,
  staged: 0,
  unstaged: 0,
  untracked: 0
}

function setRepoContext(worktrees: Parameters<typeof $repoWorktreesByCwd.set>[0][string]) {
  $repoStatusByCwd.set({ [repoPath]: repoStatus })
  $repoWorktreesByCwd.set({ [repoPath]: worktrees })
}

function openBranchMenu() {
  fireEvent.pointerDown(screen.getByRole('button', { name: 'New branch' }), {
    button: 0,
    ctrlKey: false,
    pointerType: 'mouse'
  })
}

describe('CodingStatusRow branch actions', () => {
  beforeEach(() => vi.useFakeTimers())

  afterEach(() => {
    cleanup()
    _resetCodingStatusForTests()
    vi.useRealTimers()
  })

  it('opens the default worktree instead of requesting an impossible branch switch', () => {
    setRepoContext([
      { branch: 'fix/example', detached: false, isMain: false, locked: false, path: repoPath },
      { branch: 'main', detached: false, isMain: true, locked: false, path: '/repo' }
    ])

    const onOpenWorktree = vi.fn()
    const onSwitchBranch = vi.fn(async () => undefined)

    render(
      <CodingStatusRow
        onBranchOff={vi.fn(async () => undefined)}
        onOpenWorktree={onOpenWorktree}
        onSwitchBranch={onSwitchBranch}
        repoPath={repoPath}
      />
    )

    openBranchMenu()
    fireEvent.click(screen.getByRole('menuitem', { name: 'Switch to main' }))

    expect(onOpenWorktree).toHaveBeenCalledWith('/repo')
    expect(onSwitchBranch).not.toHaveBeenCalled()
  })

  it('switches normally when no worktree owns the default branch', () => {
    setRepoContext([])

    const onOpenWorktree = vi.fn()
    const onSwitchBranch = vi.fn(async () => undefined)

    render(
      <CodingStatusRow
        onBranchOff={vi.fn(async () => undefined)}
        onOpenWorktree={onOpenWorktree}
        onSwitchBranch={onSwitchBranch}
        repoPath={repoPath}
      />
    )

    openBranchMenu()
    fireEvent.click(screen.getByRole('menuitem', { name: 'Switch to main' }))

    expect(onSwitchBranch).toHaveBeenCalledWith('main')
    expect(onOpenWorktree).not.toHaveBeenCalled()
  })
})
