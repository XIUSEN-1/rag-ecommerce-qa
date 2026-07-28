const BASE = '/api'

export async function sendMessage(sessionId, query, onChunk, onDone, onError) {
  const response = await fetch(`${BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, query })
  })

  if (!response.ok) {
    onError(`请求失败: ${response.status}`)
    return
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break

    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() || ''

    for (const line of lines) {
      if (line.startsWith('data: ')) {
        try {
          const data = JSON.parse(line.slice(6))
          if (data.type === 'stream') {
            onChunk(data.content)
          } else if (data.type === 'done') {
            onDone(data)
          } else if (data.type === 'fallback') {
            onChunk(data.answer)
            onDone(data.metadata || {})
          }
        } catch (e) {
          // ignore parse errors for incomplete chunks
        }
      }
    }
  }
}
