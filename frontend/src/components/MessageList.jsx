import React, { useEffect, useRef } from 'react'
import MessageItem from './MessageItem'
import StreamingText from './StreamingText'

const AIIcon = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M12 2L2 7l10 5 10-5-10-5z" />
    <path d="M2 17l10 5 10-5" />
    <path d="M2 12l10 5 10-5" />
  </svg>
)

const UserIcon = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <circle cx="12" cy="8" r="4" />
    <path d="M4 20c0-4 4-7 8-7s8 3 8 7" />
  </svg>
)

export default function MessageList({ messages, streamingContent, isLoading }) {
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, streamingContent])

  const hasMessages = messages.length > 1 || messages[0]?.role !== 'assistant'

  return (
    <div className="message-list">
      {!hasMessages && !isLoading && (
        <div className="welcome">
          <div className="welcome-icon">✦</div>
          <h2>嗨！我是你的私人客服哦～</h2>
          <p>退换货、物流、商品问题，我都能帮你解答😊</p>
          <div className="welcome-features">
            <span className="welcome-feature">📦 退换货政策</span>
            <span className="welcome-feature">🚚 物流查询</span>
            <span className="welcome-feature">📋 商品咨询</span>
            <span className="welcome-feature">💡 售后指引</span>
          </div>
        </div>
      )}

      {hasMessages && messages.map((msg, i) => (
        <MessageItem key={i} message={msg} />
      ))}

      {isLoading && streamingContent && (
        <div className="message assistant">
          <div className="avatar ai-avatar"><AIIcon /></div>
          <div className="bubble">
            <StreamingText text={streamingContent} />
          </div>
        </div>
      )}

      {isLoading && !streamingContent && (
        <div className="message assistant">
          <div className="avatar ai-avatar"><AIIcon /></div>
          <div className="bubble">
            <div className="typing-indicator">
              <span /><span /><span />
            </div>
          </div>
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  )
}
