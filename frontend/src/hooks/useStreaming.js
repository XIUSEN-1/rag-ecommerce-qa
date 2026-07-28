import { useState, useCallback, useRef } from 'react'
import { sendMessage } from '../api/chat'

export function useStreaming(sessionId) {
  const [messages, setMessages] = useState([
    { role: 'assistant', content: '你好！我是电商知识助手，有什么可以帮助你的？' }
  ])
  const [isLoading, setIsLoading] = useState(false)
  const [streamingContent, setStreamingContent] = useState('')
  const [sources, setSources] = useState(null)
  const abortRef = useRef(false)

  const send = useCallback(async (query) => {
    if (!query.trim() || isLoading) return

    setIsLoading(true)
    setStreamingContent('')
    setSources(null)
    abortRef.current = false

    const userMsg = { role: 'user', content: query }
    setMessages(prev => [...prev, userMsg])

    let fullContent = ''
    sendMessage(
      sessionId,
      query,
      (chunk) => {
        fullContent += chunk
        setStreamingContent(fullContent)
      },
      (meta) => {
        setMessages(prev => [...prev, { role: 'assistant', content: fullContent }])
        setStreamingContent('')
        if (meta.sources) setSources(meta.sources)
        setIsLoading(false)
      },
      (err) => {
        setMessages(prev => [...prev, {
          role: 'assistant',
          content: `❌ ${err}`
        }])
        setIsLoading(false)
      }
    )
  }, [sessionId, isLoading])

  return { messages, streamingContent, isLoading, sources, send }
}
