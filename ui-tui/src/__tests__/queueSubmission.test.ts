import { describe, expect, it } from 'vitest'

import { queueItemFromSlash } from '../app/useSubmission.js'

describe('/queue collapsed paste submission', () => {
  it('keeps the collapsed argument for display and the full multiline payload for execution', () => {
    const display = '[[ first.. [3 lines] .. last ]]'

    expect(queueItemFromSlash(`/queue ${display}`, '/queue first\nmiddle\nlast')).toEqual({
      display,
      text: 'first\nmiddle\nlast'
    })
  })

  it('supports the /q alias and rejects an empty queue command', () => {
    expect(queueItemFromSlash('/q [[ payload ]]', '/q complete payload')).toEqual({
      display: '[[ payload ]]',
      text: 'complete payload'
    })
    expect(queueItemFromSlash('/queue', '/queue')).toBeUndefined()
  })
})
