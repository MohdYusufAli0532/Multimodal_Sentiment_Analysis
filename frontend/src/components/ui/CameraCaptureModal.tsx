import * as React from "react"
import { motion, AnimatePresence } from "framer-motion"
import { Camera, X, SwitchCamera, Download } from "lucide-react"
import { Button } from "./Button"
import { cn } from "@/lib/utils"

interface CameraCaptureModalProps {
      open: boolean
      onClose: () => void
      onCapture: (file: File) => void
}

export const CameraCaptureModal: React.FC<CameraCaptureModalProps> = ({
      open,
      onClose,
      onCapture,
}) => {
      const videoRef = React.useRef<HTMLVideoElement>(null)
      const canvasRef = React.useRef<HTMLCanvasElement>(null)
      const streamRef = React.useRef<MediaStream | null>(null)
      const [facingMode, setFacingMode] = React.useState<"user" | "environment">("user")
      const [preview, setPreview] = React.useState<string | null>(null)
      const [error, setError] = React.useState<string | null>(null)
      const [isStreaming, setIsStreaming] = React.useState(false)

      const startCamera = React.useCallback(async () => {
            setError(null)
            setPreview(null)
            try {
                  // stop any existing stream
                  if (streamRef.current) {
                        streamRef.current.getTracks().forEach((t) => t.stop())
                  }
                  const stream = await navigator.mediaDevices.getUserMedia({
                        video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
                        audio: false,
                  })
                  streamRef.current = stream
                  if (videoRef.current) {
                        videoRef.current.srcObject = stream
                        await videoRef.current.play()
                  }
                  setIsStreaming(true)
            } catch (err) {
                  console.error("Camera access error:", err)
                  setError("Could not access camera. Please allow camera permissions.")
                  setIsStreaming(false)
            }
      }, [facingMode])

      React.useEffect(() => {
            if (open) {
                  startCamera()
            }
            return () => {
                  if (streamRef.current) {
                        streamRef.current.getTracks().forEach((t) => t.stop())
                        streamRef.current = null
                  }
                  setIsStreaming(false)
                  setPreview(null)
            }
      }, [open, startCamera])

      const handleCapture = () => {
            if (!videoRef.current || !canvasRef.current) return
            const video = videoRef.current
            const canvas = canvasRef.current
            canvas.width = video.videoWidth
            canvas.height = video.videoHeight
            const ctx = canvas.getContext("2d")
            if (!ctx) return
            ctx.drawImage(video, 0, 0)
            const dataUrl = canvas.toDataURL("image/jpeg", 0.92)
            setPreview(dataUrl)

            // stop stream after capture
            if (streamRef.current) {
                  streamRef.current.getTracks().forEach((t) => t.stop())
                  setIsStreaming(false)
            }
      }

      const handleAccept = () => {
            if (!canvasRef.current) return
            canvasRef.current.toBlob(
                  (blob) => {
                        if (blob) {
                              const file = new File([blob], `camera-capture-${Date.now()}.jpg`, {
                                    type: "image/jpeg",
                              })
                              onCapture(file)
                              onClose()
                        }
                  },
                  "image/jpeg",
                  0.92
            )
      }

      const handleRetake = () => {
            setPreview(null)
            startCamera()
      }

      const toggleFacing = () => {
            setFacingMode((prev) => (prev === "user" ? "environment" : "user"))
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
                                                <div className="p-2 rounded-lg bg-orange-500/20">
                                                      <Camera className="h-5 w-5 text-orange-400" />
                                                </div>
                                                <h3 className="text-lg font-semibold text-white">
                                                      Camera Capture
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
                                                            <Camera className="h-8 w-8 text-red-400" />
                                                      </div>
                                                      <p className="text-red-400 text-sm mb-4">{error}</p>
                                                      <Button variant="ghost" onClick={startCamera}>
                                                            Try Again
                                                      </Button>
                                                </div>
                                          ) : (
                                                <div className="relative rounded-xl overflow-hidden bg-black aspect-video">
                                                      {/* Live video */}
                                                      <video
                                                            ref={videoRef}
                                                            autoPlay
                                                            playsInline
                                                            muted
                                                            className={cn(
                                                                  "w-full h-full object-cover transition-opacity duration-300",
                                                                  preview ? "opacity-0 absolute" : "opacity-100"
                                                            )}
                                                      />

                                                      {/* Preview image */}
                                                      {preview && (
                                                            <motion.img
                                                                  initial={{ opacity: 0 }}
                                                                  animate={{ opacity: 1 }}
                                                                  src={preview}
                                                                  alt="Captured frame"
                                                                  className="w-full h-full object-cover"
                                                            />
                                                      )}

                                                      {/* Streaming indicator */}
                                                      {isStreaming && !preview && (
                                                            <div className="absolute top-3 left-3 flex items-center gap-2 bg-black/50 backdrop-blur-sm rounded-full px-3 py-1.5">
                                                                  <span className="h-2 w-2 rounded-full bg-red-500 animate-pulse" />
                                                                  <span className="text-xs text-white font-medium">LIVE</span>
                                                            </div>
                                                      )}
                                                </div>
                                          )}

                                          {/* Hidden canvas for capture */}
                                          <canvas ref={canvasRef} className="hidden" />
                                    </div>

                                    {/* Footer */}
                                    <div className="flex items-center justify-between px-5 py-4 border-t border-white/10 bg-white/[0.02]">
                                          {preview ? (
                                                <>
                                                      <Button
                                                            variant="ghost"
                                                            onClick={handleRetake}
                                                            className="text-gray-400 hover:text-white"
                                                      >
                                                            <SwitchCamera className="h-4 w-4 mr-2" />
                                                            Retake
                                                      </Button>
                                                      <Button
                                                            onClick={handleAccept}
                                                            className="bg-gradient-to-r from-orange-500 to-amber-500 hover:from-orange-600 hover:to-amber-600 text-white gap-2 shadow-lg shadow-orange-500/20"
                                                      >
                                                            <Download className="h-4 w-4" />
                                                            Use Photo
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
                                                            onClick={handleCapture}
                                                            disabled={!isStreaming}
                                                            className="bg-gradient-to-r from-orange-500 to-amber-500 hover:from-orange-600 hover:to-amber-600 text-white shadow-lg shadow-orange-500/20"
                                                      >
                                                            <Camera className="h-4 w-4 mr-2" />
                                                            Capture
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
