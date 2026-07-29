import { useState, useCallback, useRef } from 'react'
import { sendMessage } from '../api/chat'

export function useStreaming(sessionId) {
  const [messages, setMessages] = useState([
    { role: 'assistant', content: '你好呀！我是你的私人客服哦～有什么关于退换货、物流、商品的问题都可以问我，随时为你服务😊', message_id: '' }
  ])
  const [isLoading, setIsLoading] = useState(false)
  const [streamingContent, setStreamingContent] = useState('')
  const [sources, setSources] = useState(null)
  const [isFallback, setIsFallback] = useState(false)
  const abortRef = useRef(null)  // AbortController

  const cancel = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
    setIsLoading(false)
    setStreamingContent('')
  }, [])

  const send = useCallback(async (query) => {
    if (!query.trim() || isLoading) return

    const abortController = new AbortController()
    abortRef.current = abortController

    setIsLoading(true)
    setStreamingContent('')
    setSources(null)
    setIsFallback(false)

    const userMsg = { role: 'user', content: query, message_id: '' }
    setMessages(prev => [...prev, userMsg])

    let fullContent = ''
    let lastMessageId = ''

    sendMessage(
      sessionId,
      query,
      // onChunk
      (chunk) => {
        if (abortController.signal.aborted) return
        fullContent += chunk
        setStreamingContent(fullContent)
      },
      // onDone
      (meta) => {
        if (abortController.signal.aborted) return
        lastMessageId = meta.message_id || ''
        setMessages(prev => {
          const updated = [...prev]
          const content = fullContent || streamingContent
          const lastIdx = updated.length - 1
          if (lastIdx >= 0 && updated[lastIdx].role === 'assistant' && !updated[lastIdx].content.startsWith('你好')) {
            updated[lastIdx] = { role: 'assistant', content, message_id: lastMessageId }
          } else {
            updated.push({ role: 'assistant', content, message_id: lastMessageId })
          }
          return updated
        })
        setStreamingContent('')
        if (meta.sources) setSources(meta.sources)
        // 兜底判断：sources 为空且非缓存 → 标记为 fallback
        const noSources = !meta.sources || meta.sources.length === 0
        const notCached = !meta.cached
        setIsFallback(noSources && notCached)
        setIsLoading(false)
        abortRef.current = null
      },
      // onError
      (err) => {
        if (abortController.signal.aborted) return
        setMessages(prev => [...prev, {
          role: 'assistant',
          content: `❌ ${err}`,
          message_id: ''
        }])
        setIsLoading(false)
        abortRef.current = null
      },
      // opts
      { signal: abortController.signal }
    )
  }, [sessionId, isLoading, streamingContent])

  return { messages, streamingContent, isLoading, sources, isFallback, send, cancel }
}
