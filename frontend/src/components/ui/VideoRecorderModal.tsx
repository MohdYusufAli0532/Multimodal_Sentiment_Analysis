import * as React from "react"
import { motion, AnimatePresence } from "framer-motion"
import { Video, X, Square, SwitchCamera } from "lucide-react"
import { Button } from "./Button"
import { cn } from "@/lib/utils"

interface VideoRecorderModalProps {
      open: boolean
      onClose: () => void
      onRecord: (file: File) => void
}

export const VideoRecorderModal: React.FC<VideoRecorderModalProps> = ({
      open,
      onClose,
      onRecord,
}) => {
      const videoRef = React.useRef<HTMLVideoElement>(null)
      const previewRef = React.useRef<HTMLVideoElement>(null)
      const streamRef = React.useRef<MediaStream | null>(null)
      const mediaRecorderRef = React.useRef<MediaRecorder | null>(null)
      const chunksRef = React.useRef<Blob[]>([])

      const [facingMode, setFacingMode] = React.useState<"user" | "environment">("user")
      const [recording, setRecording] = React.useState(false)
      const [duration, setDuration] = React.useState(0)
      const [videoBlob, setVideoBlob] = React.useState<Blob | null>(null)
      const [videoUrl, setVideoUrl] = React.useState<string | null>(null)
      const [error, setError] = React.useState<string | null>(null)
      const [isStreaming, setIsStreaming] = React.useState(false)

      const intervalRef = React.useRef<ReturnType<typeof setInterval> | null>(null)

      const startCamera = React.useCallback(async () => {
            setError(null)
            setVideoBlob(null)
            if (videoUrl) URL.revokeObjectURL(videoUrl)
            setVideoUrl(null)
            setDuration(0)

            try {
                  if (streamRef.current) {
                        streamRef.current.getTracks().forEach((t) => t.stop())
                  }
                  const stream = await navigator.mediaDevices.getUserMedia({
                        video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
                        audio: true,
                  })
                  streamRef.current = stream
                  if (videoRef.current) {
                        videoRef.current.srcObject = stream
                        await videoRef.current.play()
                  }
                  setIsStreaming(true)
            } catch (err) {
                  console.error("Camera/mic access error:", err)
                  setError("Could not access camera & microphone. Please allow permissions.")
                  setIsStreaming(false)
            }
      }, [facingMode])

      React.useEffect(() => {
            if (open) {
                  startCamera()
            }
            return () => {
                  stopEverything()
                  setIsStreaming(false)
                  setRecording(false)
                  setVideoBlob(null)
                  if (videoUrl) URL.revokeObjectURL(videoUrl)
                  setVideoUrl(null)
                  setDuration(0)
                  setError(null)
            }
      }, [open, startCamera])

      const stopEverything = () => {
            if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
                  mediaRecorderRef.current.stop()
            }
            if (streamRef.current) {
                  streamRef.current.getTracks().forEach((t) => t.stop())
                  streamRef.current = null
            }
            if (intervalRef.current) {
                  clearInterval(intervalRef.current)
                  intervalRef.current = null
            }
      }

      const getMimeType = (): string => {
            // Prefer webm with VP9 codec, fall back to whatever is supported
            const types = [
                  "video/webm;codecs=vp9,opus",
                  "video/webm;codecs=vp8,opus",
                  "video/webm",
                  "video/mp4",
            ]
            for (const t of types) {
                  if (MediaRecorder.isTypeSupported(t)) return t
            }
            return ""
      }

      const startRecording = () => {
            if (!streamRef.current) return
            chunksRef.current = []
            setVideoBlob(null)
            if (videoUrl) URL.revokeObjectURL(videoUrl)
            setVideoUrl(null)
            setDuration(0)

            const mimeType = getMimeType()
            const options: MediaRecorderOptions = mimeType ? { mimeType } : {}
            const recorder = new MediaRecorder(streamRef.current, options)
            mediaRecorderRef.current = recorder

            recorder.ondataavailable = (e) => {
                  if (e.data.size > 0) chunksRef.current.push(e.data)
            }

            recorder.onstop = () => {
                  const blob = new Blob(chunksRef.current, {
                        type: recorder.mimeType || "video/webm",
                  })
                  setVideoBlob(blob)
                  setVideoUrl(URL.createObjectURL(blob))
            }

            recorder.start(100)
            setRecording(true)

            const start = Date.now()
            intervalRef.current = setInterval(() => {
                  setDuration(Math.floor((Date.now() - start) / 1000))
            }, 250)
      }

      const stopRecording = () => {
            if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
                  mediaRecorderRef.current.stop()
            }
            if (intervalRef.current) {
                  clearInterval(intervalRef.current)
            }
            setRecording(false)
            // Keep the stream running for potential re-record
      }

      const handleAccept = () => {
            if (!videoBlob) return
            const ext = videoBlob.type.includes("mp4") ? "mp4" : "webm"
            const file = new File([videoBlob], `video-recording-${Date.now()}.${ext}`, {
                  type: videoBlob.type,
            })
            onRecord(file)
            onClose()
      }

      const handleReRecord = () => {
            setVideoBlob(null)
            if (videoUrl) URL.revokeObjectURL(videoUrl)
            setVideoUrl(null)
            setDuration(0)
            startCamera()
      }

      const toggleFacing = () => {
            setFacingMode((prev) => (prev === "user" ? "environment" : "user"))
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
                                    className="relative w-full max-w-lg mx-4 rounded-2xl border border-white/10 bg-surface shadow-2xl overflow-hidden"
                                    onClick={(e) => e.stopPropagation()}
                              >
                                    {/* Header */}
                                    <div className="flex items-center justify-between px-5 py-4 border-b border-white/10">
                                          <div className="flex items-center gap-2">
                                                <div className="p-2 rounded-lg bg-red-500/20">
                                                      <Video className="h-5 w-5 text-red-400" />
                                                </div>
                                                <h3 className="text-lg font-semibold text-white">
                                                      Video Recorder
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
                                    <div className="p-5">
                                          {error ? (
                                                <div className="flex flex-col items-center justify-center py-12 text-center">
                                                      <div className="p-4 rounded-full bg-red-500/10 mb-4">
                                                            <Video className="h-8 w-8 text-red-400" />
                                                      </div>
                                                      <p className="text-red-400 text-sm mb-4">{error}</p>
                                                      <Button variant="ghost" onClick={startCamera}>
                                                            Try Again
                                                      </Button>
                                                </div>
                                          ) : videoUrl ? (
                                                /* Review recorded video */
                                                <div className="relative rounded-xl overflow-hidden bg-black aspect-video">
                                                      <video
                                                            ref={previewRef}
                                                            src={videoUrl}
                                                            controls
                                                            className="w-full h-full object-cover"
                                                      />
                                                </div>
                                          ) : (
                                                /* Live camera feed */
                                                <div className="relative rounded-xl overflow-hidden bg-black aspect-video">
                                                      <video
                                                            ref={videoRef}
                                                            autoPlay
                                                            playsInline
                                                            muted
                                                            className="w-full h-full object-cover"
                                                      />

                                                      {/* Recording indicator */}
                                                      {recording && (
                                                            <div className="absolute top-3 left-3 flex items-center gap-2 bg-black/50 backdrop-blur-sm rounded-full px-3 py-1.5">
                                                                  <span className="h-2 w-2 rounded-full bg-red-500 animate-pulse" />
                                                                  <span className="text-xs text-white font-medium">
                                                                        REC
                                                                  </span>
                                                                  <span className="text-xs text-red-300 font-mono">
                                                                        {formatTime(duration)}
                                                                  </span>
                                                            </div>
                                                      )}

                                                      {/* Streaming but not recording */}
                                                      {isStreaming && !recording && (
                                                            <div className="absolute top-3 left-3 flex items-center gap-2 bg-black/50 backdrop-blur-sm rounded-full px-3 py-1.5">
                                                                  <span className="h-2 w-2 rounded-full bg-green-500" />
                                                                  <span className="text-xs text-white font-medium">
                                                                        READY
                                                                  </span>
                                                            </div>
                                                      )}
                                                </div>
                                          )}
                                    </div>

                                    {/* Footer */}
                                    <div className="flex items-center justify-between px-5 py-4 border-t border-white/10 bg-white/[0.02]">
                                          {videoUrl ? (
                                                <>
                                                      <Button
                                                            variant="ghost"
                                                            onClick={handleReRecord}
                                                            className="text-gray-400 hover:text-white"
                                                      >
                                                            <SwitchCamera className="h-4 w-4 mr-2" />
                                                            Re-record
                                                      </Button>
                                                      <Button
                                                            onClick={handleAccept}
                                                            className="bg-gradient-to-r from-red-500 to-rose-500 hover:from-red-600 hover:to-rose-600 text-white gap-2 shadow-lg shadow-red-500/20"
                                                      >
                                                            <Video className="h-4 w-4" />
                                                            Use Video
                                                      </Button>
                                                </>
                                          ) : recording ? (
                                                <>
                                                      <span className="text-sm text-gray-400 font-mono">
                                                            {formatTime(duration)}
                                                      </span>
                                                      <Button
                                                            onClick={stopRecording}
                                                            className="bg-gradient-to-r from-red-500 to-rose-500 hover:from-red-600 hover:to-rose-600 text-white gap-2 shadow-lg shadow-red-500/20"
                                                      >
                                                            <Square className="h-4 w-4 fill-white" />
                                                            Stop Recording
                                                      </Button>
                                                </>
                                          ) : (
                                                <>
                                                      <Button
                                                            variant="ghost"
                                                            onClick={toggleFacing}
                                                            className="text-gray-400 hover:text-white"
                                                            disabled={!isStreaming}
                                                      >
                                                            <SwitchCamera className="h-4 w-4 mr-2" />
                                                            Flip
                                                      </Button>
                                                      <Button
                                                            onClick={startRecording}
                                                            disabled={!isStreaming}
                                                            className={cn(
                                                                  "bg-gradient-to-r from-red-500 to-rose-500 hover:from-red-600 hover:to-rose-600 text-white gap-2 shadow-lg shadow-red-500/20",
                                                                  !isStreaming && "opacity-50 cursor-not-allowed"
                                                            )}
                                                      >
                                                            <Video className="h-4 w-4" />
                                                            Start Recording
                                                      </Button>
                                                </>
                                          )}
                                    </div>
                              </motion.div>
                        </motion.div>
                  )}
            </AnimatePresence>
      )
}
