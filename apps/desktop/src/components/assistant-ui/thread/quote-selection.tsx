import type { MouseEvent, ReactElement } from 'react'
import { useCallback, useRef } from 'react'

import { requestComposerFocus, requestComposerInsert } from '@/app/chat/composer/focus'
import { ContextMenu, ContextMenuContent, ContextMenuItem, ContextMenuTrigger } from '@/components/ui/context-menu'
import { useI18n } from '@/i18n'

export function quoteSelectedText(text: string): string {
  return text
    .replace(/\r\n?/g, '\n')
    .split('\n')
    .map(line => `> ${line}`)
    .join('\n')
}

export function hasSelectedTextWithin(target: EventTarget | null): boolean {
  const container = target instanceof Node ? target : null
  const selection = window.getSelection()
  const range = selection?.rangeCount ? selection.getRangeAt(0) : null

  return Boolean(container && selection?.toString().trim() && range && container.contains(range.commonAncestorContainer))
}

export function QuoteSelectionContextMenu({ children }: { children: ReactElement }) {
  const { t } = useI18n()
  const selectedTextRef = useRef('')

  const handleContextMenu = useCallback((event: MouseEvent) => {
    const selection = window.getSelection()
    const text = selection?.toString() ?? ''

    if (!hasSelectedTextWithin(event.currentTarget)) {
      selectedTextRef.current = ''
      event.preventDefault()
      return
    }

    selectedTextRef.current = text
  }, [])

  const quote = useCallback(() => {
    const text = selectedTextRef.current

    if (!text.trim()) {
      return
    }

    requestComposerInsert(quoteSelectedText(text), { mode: 'block', target: 'active' })
    requestComposerFocus('active')
  }, [])

  return (
    <ContextMenu>
      <ContextMenuTrigger asChild onContextMenu={handleContextMenu}>
        {children}
      </ContextMenuTrigger>
      <ContextMenuContent>
        <ContextMenuItem onSelect={quote}>{t.assistant.thread.quoteInNewMessage}</ContextMenuItem>
      </ContextMenuContent>
    </ContextMenu>
  )
}
