import * as React from "react"
import { motion, AnimatePresence } from "framer-motion"
import { Mic, X, Square, Play } from "lucide-react"
import { Button } from "./Button"
import { cn } from "@/lib/utils"

interface AudioRecorderModalProps {
      open: boolean
      onClose: () => void
      onRecord: (file: File) => void
}

/**
 * Encode raw PCM float32 samples into a WAV Blob.
 */
function encodeWAV(samples: Float32Array, sampleRate: number): Blob {
      const buffer = new ArrayBuffer(44 + samples.length * 2)
      const view = new DataView(buffer)

      // RIFF header
      const writeString = (offset: number, str: string) => {
            for (let i = 0; i < str.length; i++) {
                  view.setUint8(offset + i, str.charCodeAt(i))
            }
      }

      writeString(0, "RIFF")
      view.setUint32(4, 36 + samples.length * 2, true)
      writeString(8, "WAVE")

      // fmt sub-chunk
      writeString(12, "fmt ")
      view.setUint32(16, 16, true) // chunk size
      view.setUint16(20, 1, true) // PCM
      view.setUint16(22, 1, true) // mono
      view.setUint32(24, sampleRate, true)
      view.setUint32(28, sampleRate * 2, true) // byte rate
      view.setUint16(32, 2, true) // block align
      view.setUint16(34, 16, true) // bits per sample

      // data sub-chunk
      writeString(36, "data")
      view.setUint32(40, samples.length * 2, true)

      // PCM samples – clamp to int16 range
      let offset = 44
      for (let i = 0; i < samples.length; i++, offset += 2) {
            const s = Math.max(-1, Math.min(1, samples[i]))
            view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true)
      }

      return new Blob([buffer], { type: "audio/wav" })
}

export const AudioRecorderModal: React.FC<AudioRecorderModalProps> = ({
      open,
      onClose,
      onRecord,
}) => {
      const mediaRecorderRef = React.useRef<MediaRecorder | null>(null)
      const audioContextRef = React.useRef<AudioContext | null>(null)
      const analyserRef = React.useRef<AnalyserNode | null>(null)
      const streamRef = React.useRef<MediaStream | null>(null)
      const chunksRef = React.useRef<Blob[]>([])
      const canvasRef = React.useRef<HTMLCanvasElement>(null)
      const animFrameRef = React.useRef<number>(0)

      const [recording, setRecording] = React.useState(false)
      const [duration, setDuration] = React.useState(0)
      const [audioBlob, setAudioBlob] = React.useState<Blob | null>(null)
      const [audioUrl, setAudioUrl] = React.useState<string | null>(null)
      const [error, setError] = React.useState<string | null>(null)

      const intervalRef = React.useRef<ReturnType<typeof setInterval> | null>(null)

      // Clean up on close
      React.useEffect(() => {
            if (!open) {
                  stopEverything()
                  setRecording(false)
                  setDuration(0)
                  setAudioBlob(null)
                  if (audioUrl) URL.revokeObjectURL(audioUrl)
                  setAudioUrl(null)
                  setError(null)
            }
      }, [open])

      const stopEverything = () => {
            if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
                  mediaRecorderRef.current.stop()
            }
            if (streamRef.current) {
                  streamRef.current.getTracks().forEach((t) => t.stop())
                  streamRef.current = null
            }
            if (audioContextRef.current) {
                  audioContextRef.current.close()
                  audioContextRef.current = null
            }
            if (intervalRef.current) {
                  clearInterval(intervalRef.current)
                  intervalRef.current = null
            }
            if (animFrameRef.current) {
                  cancelAnimationFrame(animFrameRef.current)
                  animFrameRef.current = 0
            }
      }

      const drawWaveform = () => {
            if (!analyserRef.current || !canvasRef.current) return
            const analyser = analyserRef.current
            const canvas = canvasRef.current
            const ctx = canvas.getContext("2d")
            if (!ctx) return

            const bufLen = analyser.frequencyBinCount
            const dataArray = new Uint8Array(bufLen)

            const draw = () => {
                  animFrameRef.current = requestAnimationFrame(draw)
                  analyser.getByteTimeDomainData(dataArray)

                  ctx.fillStyle = "rgba(0, 0, 0, 0.1)"
                  ctx.fillRect(0, 0, canvas.width, canvas.height)

                  ctx.lineWidth = 2
                  ctx.strokeStyle = "#a855f7" // purple-500
                  ctx.beginPath()

                  const sliceWidth = canvas.width / bufLen
                  let x = 0
                  for (let i = 0; i < bufLen; i++) {
                        const v = dataArray[i] / 128.0
                        const y = (v * canvas.height) / 2
                        if (i === 0) ctx.moveTo(x, y)
                        else ctx.lineTo(x, y)
                        x += sliceWidth
                  }
                  ctx.lineTo(canvas.width, canvas.height / 2)
                  ctx.stroke()
            }
            draw()
      }

      const startRecording = async () => {
            setError(null)
            setAudioBlob(null)
            if (audioUrl) URL.revokeObjectURL(audioUrl)
            setAudioUrl(null)
            setDuration(0)
            chunksRef.current = []

            try {
                  const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
                  streamRef.current = stream

                  // Set up analyser for visualization
                  const audioCtx = new AudioContext()
                  audioContextRef.current = audioCtx
                  const source = audioCtx.createMediaStreamSource(stream)
                  const analyser = audioCtx.createAnalyser()
                  analyser.fftSize = 2048
                  source.connect(analyser)
                  analyserRef.current = analyser

                  // MediaRecorder
                  const recorder = new MediaRecorder(stream)
                  mediaRecorderRef.current = recorder

                  recorder.ondataavailable = (e) => {
                        if (e.data.size > 0) chunksRef.current.push(e.data)
                  }

                  recorder.onstop = async () => {
                        // Decode chunks and re-encode as WAV
                        const rawBlob = new Blob(chunksRef.current, { type: recorder.mimeType })
                        try {
                              const arrBuf = await rawBlob.arrayBuffer()
                              const decodeCtx = new AudioContext()
                              const audioBuffer = await decodeCtx.decodeAudioData(arrBuf)
                              const pcm = audioBuffer.getChannelData(0)
                              const wavBlob = encodeWAV(pcm, audioBuffer.sampleRate)
                              setAudioBlob(wavBlob)
                              setAudioUrl(URL.createObjectURL(wavBlob))
                              decodeCtx.close()
                        } catch {
                              // Fallback: use the raw blob if WAV encoding fails
                              setAudioBlob(rawBlob)
                              setAudioUrl(URL.createObjectURL(rawBlob))
                        }
                  }

                  recorder.start(100)
                  setRecording(true)

                  // Timer
                  const start = Date.now()
                  intervalRef.current = setInterval(() => {
                        setDuration(Math.floor((Date.now() - start) / 1000))
                  }, 250)

                  // Waveform
                  drawWaveform()
            } catch (err) {
                  console.error("Microphone access error:", err)
                  setError("Could not access microphone. Please allow microphone permissions.")
            }
      }

      const stopRecording = () => {
            if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
                  mediaRecorderRef.current.stop()
            }
            if (streamRef.current) {
                  streamRef.current.getTracks().forEach((t) => t.stop())
            }
            if (intervalRef.current) {
                  clearInterval(intervalRef.current)
            }
            if (animFrameRef.current) {
                  cancelAnimationFrame(animFrameRef.current)
            }
            if (audioContextRef.current) {
                  audioContextRef.current.close()
                  audioContextRef.current = null
            }
            setRecording(false)
      }

      const handleAccept = () => {
            if (!audioBlob) return
            const file = new File([audioBlob], `audio-recording-${Date.now()}.wav`, {
                  type: "audio/wav",
            })
            onRecord(file)
            onClose()
      }

      const formatTime = (secs: number) => {
            const m = Math.floor(secs / 60)
                  .toString()
                  .padStart(2, "0")
            const s = (secs % 60).toString().padStart(2, "0")
            return `${m}:${s}`
      }

      if (!open) return null

      return (
            <AnimatePresence>
                  {open && (
                        <motion.div
                              initial={{ opacity: 0 }}
                              animate={{ opacity: 1 }}
                              exit={{ opacity: 0 }}
                              className="fixed inset-0 z-[100] flex items-center justify-center bg-black/70 backdrop-blur-sm"
                              onClick={onClose}
                        >
                              <motion.div
                                    initial={{ opacity: 0, scale: 0.9, y: 20 }}
                                    animate={{ opacity: 1, scale: 1, y: 0 }}
                                    exit={{ opacity: 0, scale: 0.9, y: 20 }}
                                    transition={{ type: "spring", damping: 25, stiffness: 300 }}
                                    className="relative w-full max-w-md mx-4 rounded-2xl border border-white/10 bg-surface shadow-2xl overflow-hidden"
                                    onClick={(e) => e.stopPropagation()}
                              >
                                    {/* Header */}
                                    <div className="flex items-center justify-between px-5 py-4 border-b border-white/10">
                                          <div className="flex items-center gap-2">
                                                <div className="p-2 rounded-lg bg-purple-500/20">
                                                      <Mic className="h-5 w-5 text-purple-400" />
                                                </div>
                                                <h3 className="text-lg font-semibold text-white">
                                                      Audio Recorder
                                                </h3>
                                          </div>
                                          <button
                                                onClick={onClose}
                                                className="rounded-full p-1.5 hover:bg-white/10 text-gray-400 hover:text-white transition-colors"
                                          >
                                                <X className="h-5 w-5" />
                                          </button>
                                    </div>

                                    {/* Body */}
                                    <div className="p-6 flex flex-col items-center">
                                          {error ? (
                                                <div className="flex flex-col items-center justify-center py-8 text-center">
                                                      <div className="p-4 rounded-full bg-red-500/10 mb-4">
                                                            <Mic className="h-8 w-8 text-red-400" />
                                                      </div>
                                                      <p className="text-red-400 text-sm mb-4">{error}</p>
                                                      <Button variant="ghost" onClick={startRecording}>
                                                            Try Again
                                                      </Button>
                                                </div>
                                          ) : audioUrl ? (
                                                /* Playback preview */
                                                <div className="w-full flex flex-col items-center gap-4 py-4">
                                                      <div className="text-3xl font-mono text-purple-400 font-bold">
                                                            {formatTime(duration)}
                                                      </div>
                                                      <audio controls src={audioUrl} className="w-full rounded-lg" />
                                                </div>
                                          ) : (
                                                /* Recording UI */
                                                <div className="w-full flex flex-col items-center gap-4 py-4">
                                                      {/* Timer */}
                                                      <div className="flex items-center gap-3">
                                                            {recording && (
                                                                  <span className="h-3 w-3 rounded-full bg-red-500 animate-pulse" />
                                                            )}
                                                            <span
                                                                  className={cn(
                                                                        "text-4xl font-mono font-bold transition-colors",
                                                                        recording ? "text-purple-400" : "text-gray-500"
                                                                  )}
                                                            >
                                                                  {formatTime(duration)}
                                                            </span>
                                                      </div>

                                                      {/* Waveform canvas */}
                                                      <canvas
                                                            ref={canvasRef}
                                                            width={360}
                                                            height={80}
                                                            className="w-full rounded-lg bg-black/30"
                                                      />

                                                      {/* Record / Stop button */}
                                                      {!recording ? (
                                                            <button
                                                                  onClick={startRecording}
                                                                  className="group relative h-20 w-20 rounded-full bg-gradient-to-br from-purple-500 to-fuchsia-500 shadow-lg shadow-purple-500/30 hover:shadow-purple-500/50 transition-all hover:scale-105 active:scale-95 flex items-center justify-center"
                                                            >
                                                                  <Mic className="h-8 w-8 text-white" />
                                                                  <span className="absolute inset-0 rounded-full border-2 border-purple-400/30 animate-ping" />
                                                            </button>
                                                      ) : (
                                                            <button
                                                                  onClick={stopRecording}
                                                                  className="group h-20 w-20 rounded-full bg-gradient-to-br from-red-500 to-rose-500 shadow-lg shadow-red-500/30 hover:shadow-red-500/50 transition-all hover:scale-105 active:scale-95 flex items-center justify-center"
                                                            >
                                                                  <Square className="h-7 w-7 text-white fill-white" />
                                                            </button>
                                                      )}
                                                </div>
                                          )}
                                    </div>

                                    {/* Footer */}
                                    {audioUrl && (
                                          <div className="flex items-center justify-between px-5 py-4 border-t border-white/10 bg-white/[0.02]">
                                                <Button
                                                      variant="ghost"
                                                      onClick={() => {
                                                            setAudioBlob(null)
                                                            if (audioUrl) URL.revokeObjectURL(audioUrl)
                                                            setAudioUrl(null)
                                                            setDuration(0)
                                                      }}
                                                      className="text-gray-400 hover:text-white"
                                                >
                                                      <Play className="h-4 w-4 mr-2 rotate-180" />
                                                      Re-record
                                                </Button>
                                                <Button
                                                      onClick={handleAccept}
                                                      className="bg-gradient-to-r from-purple-500 to-fuchsia-500 hover:from-purple-600 hover:to-fuchsia-600 text-white gap-2 shadow-lg shadow-purple-500/20"
                                                >
                                                      <Mic className="h-4 w-4" />
                                                      Use Recording
                                                </Button>
                                          </div>
                                    )}
                              </motion.div>
                        </motion.div>
                  )}
            </AnimatePresence>
      )
}
