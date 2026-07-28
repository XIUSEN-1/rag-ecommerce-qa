import React from 'react'

export default function FeedbackButtons({ sessionId, messages, streamingContent }) {
  const [voted, setVoted] = React.useState({})

  const handleFeedback = async (messageId, feedback) => {
    if (voted[messageId]) return
    try {
      await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          message_id: messageId,
          feedback
        })
      })
      setVoted(prev => ({ ...prev, [messageId]: feedback }))
    } catch (e) {
      console.error('Feedback error:', e)
    }
  }

  const lastAssistantMsg = [...messages].reverse().find(m => m.role === 'assistant')
  if (!lastAssistantMsg || streamingContent) return null

  const msgId = lastAssistantMsg.content.slice(0, 32) // 简化：用内容前32字符当ID
  const isVoted = voted[msgId]

  return (
    <div className="feedback-buttons">
      <span className="feedback-label">这个回答有帮助吗？</span>
      <button
        className={`feedback-btn ${isVoted === 'up' ? 'active' : ''}`}
        onClick={() => handleFeedback(msgId, 'up')}
        disabled={!!isVoted}
      >
        👍 有用
      </button>
      <button
        className={`feedback-btn ${isVoted === 'down' ? 'active' : ''}`}
        onClick={() => handleFeedback(msgId, 'down')}
        disabled={!!isVoted}
      >
        👎 没用
      </button>
    </div>
  )
}
