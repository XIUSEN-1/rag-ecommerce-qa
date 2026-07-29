import React from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

export default function StreamingText({ text }) {
  return (
    <div className="streaming-text">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>
        {text}
      </ReactMarkdown>
      <span className="cursor">▊</span>
    </div>
  )
}
