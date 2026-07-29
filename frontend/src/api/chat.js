const BASE = '/api'
const FETCH_TIMEOUT = 30000 // 30s 超时

/**
 * 发送消息到后端，通过 SSE 流式接收回答
 *
 * @param {string} sessionId - 会话 ID
 * @param {string} query - 用户问题
 * @param {(content: string) => void} onChunk - 收到文本片段回调
 * @param {(meta: object) => void} onDone - 收到完成信号回调
 * @param {(err: string) => void} onError - 错误回调
 * @param {object} [opts] - 附加选项
 * @param {AbortSignal} [opts.signal] - 外部取消信号
 */
export async function sendMessage(sessionId, query, onChunk, onDone, onError, opts) {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), FETCH_TIMEOUT)
  const signal = opts?.signal || controller.signal

  // 外部信号也连接到 controller
  if (opts?.signal) {
    opts.signal.addEventListener('abort', () => controller.abort(), { once: true })
  }

  try {
    const response = await fetch(`${BASE}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, query }),
      signal: controller.signal,
    })

    clearTimeout(timeoutId)

    if (!response.ok) {
      onError(`请求失败: ${response.status} ${response.statusText}`)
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
              onDone({
                message_id: data.message_id || '',
                sources: data.sources || [],
                latency_ms: data.latency_ms || 0,
                cached: data.cached || false,
              })
            } else if (data.type === 'fallback') {
              onChunk(data.answer)
              const meta = data.metadata || {}
              onDone({
                message_id: meta.message_id || '',
                sources: [],
                latency_ms: 0,
                is_fallback: true,
              })
            }
          } catch (e) {
            // 忽略不完整的 SSE 行
          }
        }
      }
    }
  } catch (err) {
    clearTimeout(timeoutId)
    if (err.name === 'AbortError') {
      onError('请求超时，请稍后重试')
    } else {
      onError(`网络错误: ${err.message || '无法连接到服务器'}`)
    }
  }
}
