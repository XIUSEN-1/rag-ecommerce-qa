import React, { useEffect, useRef } from 'react'
import MessageItem from './MessageItem'
import StreamingText from './StreamingText'

export default function MessageList({ messages, streamingContent, sources, showRetrieval, setShowRetrieval, isLoading }) {
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, streamingContent])

  return (
    <div className="message-list">
      {messages.map((msg, i) => (
        <MessageItem key={i} message={msg} />
      ))}

      {isLoading && streamingContent && (
        <div className="message assistant">
          <div className="avatar">🤖</div>
          <div className="bubble">
            <StreamingText text={streamingContent} />
          </div>
        </div>
      )}

      {isLoading && !streamingContent && (
        <div className="message assistant">
          <div className="avatar">🤖</div>
          <div className="bubble loading-dots">
            <span>●</span><span>●</span><span>●</span>
          </div>
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  )
}
