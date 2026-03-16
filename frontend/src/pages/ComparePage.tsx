import { useEffect, useState } from "react"
import { motion } from "framer-motion"
import { GitCompare, Plus, X } from "lucide-react"
import { fetchHistory, type AnalysisRecord } from "@/api/client"

const sentimentColor: Record<string, string> = {
  Positive: "bg-emerald-500/20 text-emerald-300 border-emerald-500/30",
  Negative: "bg-rose-500/20 text-rose-300 border-rose-500/30",
  Neutral: "bg-slate-500/20 text-slate-300 border-slate-500/30",
  Happy: "bg-amber-500/20 text-amber-300 border-amber-500/30",
  Sad: "bg-blue-500/20 text-blue-300 border-blue-500/30",
  Anger: "bg-red-500/20 text-red-300 border-red-500/30",
  Fear: "bg-purple-500/20 text-purple-300 border-purple-500/30",
  Surprise: "bg-cyan-500/20 text-cyan-300 border-cyan-500/30",
  Disgust: "bg-lime-500/20 text-lime-300 border-lime-500/30",
}

function getSentimentStyle(sentiment: string) {
  return sentimentColor[sentiment] ?? "bg-gray-500/20 text-gray-300 border-gray-500/30"
}

export default function ComparePage() {
  const [history, setHistory] = useState<AnalysisRecord[]>([])
  const [selected, setSelected] = useState<AnalysisRecord[]>([])
  const [pickerOpen, setPickerOpen] = useState(false)

  useEffect(() => {
    fetchHistory(0, 200)
      .then((r) => setHistory(r.items))
      .catch(console.error)
  }, [])

  const addItem = (item: AnalysisRecord) => {
    if (selected.length >= 4) return
    if (selected.find((s) => s.id === item.id)) return
    setSelected((prev) => [...prev, item])
    setPickerOpen(false)
  }

  const removeItem = (id: number) => {
    setSelected((prev) => prev.filter((s) => s.id !== id))
  }

  const available = history.filter((h) => !selected.find((s) => s.id === h.id))

  return (
    <div className="flex flex-col gap-6 max-w-5xl mx-auto w-full pt-10 pb-20">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">Compare Analyses</h1>
          <p className="text-sm text-gray-400 mt-1">
            Select 2–4 analyses for side-by-side comparison
          </p>
        </div>
        {selected.length < 4 && (
          <button
            onClick={() => setPickerOpen(true)}
            className="flex items-center gap-2 px-4 py-2 text-sm rounded-lg bg-primary/10 text-primary border border-primary/20 hover:bg-primary/20 transition"
          >
            <Plus className="h-4 w-4" /> Add Analysis
          </button>
        )}
      </div>

      {/* Comparison Grid */}
      {selected.length === 0 ? (
        <div className="flex flex-col items-center justify-center h-64 text-gray-500 gap-3">
          <GitCompare className="h-12 w-12 opacity-30" />
          <p className="text-sm">Click "Add Analysis" to start comparing</p>
        </div>
      ) : (
        <div className={`grid gap-4 ${
          selected.length <= 2 ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1 md:grid-cols-2 lg:grid-cols-4"
        }`}>
          {selected.map((item, i) => (
            <motion.div
              key={item.id}
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              className="rounded-xl bg-white/[0.03] border border-white/10 p-5 flex flex-col gap-4 relative"
            >
              <button
                onClick={() => removeItem(item.id)}
                className="absolute top-3 right-3 p-1 rounded-lg text-gray-500 hover:text-rose-400 hover:bg-rose-500/10 transition"
              >
                <X className="h-4 w-4" />
              </button>

              <div className="text-xs text-gray-500 font-mono">#{item.id}</div>

              {/* Sentiment */}
              <div className="flex flex-col items-center gap-2">
                <span
                  className={`px-3 py-1 rounded-full text-sm font-medium border ${getSentimentStyle(item.sentiment)}`}
                >
                  {item.sentiment}
                </span>
                <div className="text-2xl font-bold text-white">
                  {(item.confidence * 100).toFixed(1)}%
                </div>
                <div className="text-xs text-gray-500">confidence</div>
              </div>

              {/* Confidence Bar */}
              <div className="w-full h-2 rounded-full bg-white/5 overflow-hidden">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${item.confidence * 100}%` }}
                  transition={{ duration: 0.6, delay: i * 0.1 }}
                  className="h-full rounded-full bg-gradient-to-r from-primary to-accent"
                />
              </div>

              {/* Info */}
              <div className="space-y-2 text-xs">
                <div className="flex justify-between">
                  <span className="text-gray-500">Modality</span>
                  <span className="text-gray-300 capitalize">{item.modality}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-gray-500">Date</span>
                  <span className="text-gray-300">
                    {new Date(item.created_at).toLocaleDateString()}
                  </span>
                </div>
                {item.input_preview && (
                  <div>
                    <span className="text-gray-500">Input</span>
                    <p className="text-gray-400 mt-1 bg-white/5 rounded-lg p-2 break-words">
                      {item.input_preview.substring(0, 120)}
                    </p>
                  </div>
                )}
              </div>

              {/* Sub-results */}
              {item.sub_results.length > 0 && (
                <div className="space-y-1">
                  <span className="text-xs text-gray-500">Sub-modalities</span>
                  {item.sub_results.map((sr, j) => (
                    <div
                      key={j}
                      className="flex justify-between bg-white/5 rounded-lg px-2 py-1.5 text-xs"
                    >
                      <span className="capitalize text-gray-400">{sr.modality}</span>
                      <span className={`px-1.5 py-0.5 rounded text-[10px] border ${getSentimentStyle(sr.sentiment)}`}>
                        {sr.sentiment}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </motion.div>
          ))}
        </div>
      )}

      {/* Picker Modal */}
      {pickerOpen && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-4"
          onClick={() => setPickerOpen(false)}
        >
          <motion.div
            initial={{ scale: 0.95, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            className="bg-gray-900 border border-white/10 rounded-2xl p-6 max-w-md w-full max-h-[70vh] overflow-y-auto"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-lg font-semibold text-white">Pick an Analysis</h2>
              <button
                onClick={() => setPickerOpen(false)}
                className="p-1 rounded-lg text-gray-500 hover:text-white hover:bg-white/10 transition"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            {available.length === 0 ? (
              <p className="text-gray-500 text-sm text-center py-6">
                No more analyses available
              </p>
            ) : (
              <div className="space-y-2">
                {available.map((item) => (
                  <button
                    key={item.id}
                    onClick={() => addItem(item)}
                    className="w-full flex items-center justify-between p-3 rounded-lg bg-white/5 hover:bg-white/10 transition text-left"
                  >
                    <div className="flex-1 min-w-0">
                      <div className="text-sm text-gray-300 truncate">
                        {item.input_preview || `#${item.id}`}
                      </div>
                      <div className="text-xs text-gray-500 mt-0.5 capitalize">
                        {item.modality} • {new Date(item.created_at).toLocaleDateString()}
                      </div>
                    </div>
                    <span
                      className={`ml-3 px-2 py-0.5 rounded-full text-xs border whitespace-nowrap ${getSentimentStyle(item.sentiment)}`}
                    >
                      {item.sentiment}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </motion.div>
        </motion.div>
      )}
    </div>
  )
}
