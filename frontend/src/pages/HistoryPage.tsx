import { useEffect, useState } from "react"
import { motion, AnimatePresence } from "framer-motion"
import {
  Trash2,
  Search,
  Filter,
  ChevronDown,
  FileDown,
  Clock,
  X,
  CheckCircle2,
} from "lucide-react"
import {
  fetchHistory,
  deleteAnalysis,
  correctLabel,
  exportCsv,
  exportPdf,
  type AnalysisRecord,
} from "@/api/client"

const MODALITIES = ["all", "text", "audio", "vision", "fused", "video"]
const EMOTION_LABELS = ["joy", "sadness", "anger", "fear", "surprise", "disgust"]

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

export default function HistoryPage() {
  const [items, setItems] = useState<AnalysisRecord[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [filter, setFilter] = useState("all")
  const [search, setSearch] = useState("")
  const [page, setPage] = useState(0)
  const [detail, setDetail] = useState<AnalysisRecord | null>(null)
  const [correcting, setCorrecting] = useState(false)
  const [correctionSaved, setCorrectionSaved] = useState(false)
  const limit = 20

  const load = async () => {
    setLoading(true)
    try {
      const res = await fetchHistory(
        page * limit,
        limit,
        filter === "all" ? undefined : filter,
      )
      setItems(res.items)
      setTotal(res.total)
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
  }, [filter, page])

  const handleDelete = async (id: number) => {
    await deleteAnalysis(id)
    load()
  }

  const handleCorrection = async (id: number, label: string) => {
    setCorrecting(true)
    setCorrectionSaved(false)
    try {
      const updated = await correctLabel(id, label)
      setDetail(updated)
      // Update the item in the list too
      setItems((prev) => prev.map((i) => (i.id === id ? updated : i)))
      setCorrectionSaved(true)
      setTimeout(() => setCorrectionSaved(false), 2000)
    } catch (e) {
      console.error(e)
    } finally {
      setCorrecting(false)
    }
  }

  const filtered = search
    ? items.filter(
        (i) =>
          i.input_preview.toLowerCase().includes(search.toLowerCase()) ||
          i.sentiment.toLowerCase().includes(search.toLowerCase()),
      )
    : items

  const totalPages = Math.ceil(total / limit)

  return (
    <div className="flex flex-col gap-6 max-w-4xl mx-auto w-full pt-10 pb-20">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">Analysis History</h1>
          <p className="text-sm text-gray-400 mt-1">{total} analyses recorded</p>
        </div>
        <div className="flex gap-2">
          <a
            href={exportCsv()}
            download
            className="flex items-center gap-2 px-3 py-2 text-xs font-medium rounded-lg bg-white/5 text-gray-300 hover:bg-white/10 transition border border-white/10"
          >
            <FileDown className="h-4 w-4" /> CSV
          </a>
          <a
            href={exportPdf()}
            download
            className="flex items-center gap-2 px-3 py-2 text-xs font-medium rounded-lg bg-white/5 text-gray-300 hover:bg-white/10 transition border border-white/10"
          >
            <FileDown className="h-4 w-4" /> PDF
          </a>
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap gap-3 items-center">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-gray-500" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by input or sentiment…"
            className="w-full pl-10 pr-4 py-2 text-sm rounded-lg bg-white/5 border border-white/10 text-white placeholder:text-gray-500 focus:outline-none focus:border-primary/50 transition"
          />
        </div>

        <div className="relative">
          <Filter className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-gray-500 pointer-events-none" />
          <select
            value={filter}
            onChange={(e) => { setFilter(e.target.value); setPage(0) }}
            className="pl-10 pr-8 py-2 text-sm rounded-lg bg-white/5 border border-white/10 text-white appearance-none focus:outline-none focus:border-primary/50 transition cursor-pointer"
          >
            {MODALITIES.map((m) => (
              <option key={m} value={m} className="bg-gray-900">
                {m.charAt(0).toUpperCase() + m.slice(1)}
              </option>
            ))}
          </select>
          <ChevronDown className="absolute right-2 top-1/2 -translate-y-1/2 h-4 w-4 text-gray-500 pointer-events-none" />
        </div>
      </div>

      {/* Table */}
      <div className="rounded-xl border border-white/10 overflow-hidden">
        {loading ? (
          <div className="flex items-center justify-center h-40 text-gray-500 text-sm">
            Loading…
          </div>
        ) : filtered.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-40 text-gray-500 text-sm gap-2">
            <Clock className="h-8 w-8 opacity-40" />
            No analyses found
          </div>
        ) : (
          <table className="w-full text-sm">
            <thead className="bg-white/5 text-gray-400 text-xs uppercase tracking-wider">
              <tr>
                <th className="text-left px-4 py-3">Input</th>
                <th className="text-left px-4 py-3">Modality</th>
                <th className="text-left px-4 py-3">Sentiment</th>
                <th className="text-left px-4 py-3">Confidence</th>
                <th className="text-left px-4 py-3">Date</th>
                <th className="px-4 py-3"></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              <AnimatePresence>
                {filtered.map((item) => (
                  <motion.tr
                    key={item.id}
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0 }}
                    className="hover:bg-white/[0.03] transition cursor-pointer"
                    onClick={() => setDetail(item)}
                  >
                    <td className="px-4 py-3 text-gray-300 max-w-[250px] truncate">
                      {item.input_preview || "—"}
                    </td>
                    <td className="px-4 py-3">
                      <span className="px-2 py-0.5 rounded-full text-xs bg-white/5 text-gray-300 border border-white/10 capitalize">
                        {item.modality}
                      </span>
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`px-2 py-0.5 rounded-full text-xs border ${getSentimentStyle(item.sentiment)}`}
                      >
                        {item.sentiment}
                      </span>
                      {item.user_corrected_label && (
                        <span className="ml-1.5 px-1.5 py-0.5 rounded-full text-[10px] bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                          → {item.user_corrected_label}
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-3 text-gray-300 font-mono">
                      {(item.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 text-gray-500 text-xs">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="px-4 py-3">
                      <button
                        onClick={(e) => {
                          e.stopPropagation()
                          handleDelete(item.id)
                        }}
                        className="p-1.5 rounded-lg text-gray-500 hover:text-rose-400 hover:bg-rose-500/10 transition"
                        title="Delete"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </td>
                  </motion.tr>
                ))}
              </AnimatePresence>
            </tbody>
          </table>
        )}
      </div>

      {/* Pagination */}
      {totalPages > 1 && (
        <div className="flex items-center justify-center gap-2 text-sm">
          <button
            disabled={page === 0}
            onClick={() => setPage((p) => p - 1)}
            className="px-3 py-1.5 rounded-lg bg-white/5 border border-white/10 text-gray-400 disabled:opacity-30 hover:bg-white/10 transition"
          >
            Prev
          </button>
          <span className="text-gray-500">
            {page + 1} / {totalPages}
          </span>
          <button
            disabled={page >= totalPages - 1}
            onClick={() => setPage((p) => p + 1)}
            className="px-3 py-1.5 rounded-lg bg-white/5 border border-white/10 text-gray-400 disabled:opacity-30 hover:bg-white/10 transition"
          >
            Next
          </button>
        </div>
      )}

      {/* Detail Modal */}
      <AnimatePresence>
        {detail && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-4"
            onClick={() => setDetail(null)}
          >
            <motion.div
              initial={{ scale: 0.95, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.95, opacity: 0 }}
              className="bg-gray-900 border border-white/10 rounded-2xl p-6 max-w-lg w-full max-h-[80vh] overflow-y-auto"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-lg font-semibold text-white">
                  Analysis #{detail.id}
                </h2>
                <button
                  onClick={() => setDetail(null)}
                  className="p-1 rounded-lg text-gray-500 hover:text-white hover:bg-white/10 transition"
                >
                  <X className="h-5 w-5" />
                </button>
              </div>

              <div className="space-y-3 text-sm">
                <div className="flex justify-between">
                  <span className="text-gray-500">Modality</span>
                  <span className="text-gray-200 capitalize">{detail.modality}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-gray-500">Sentiment</span>
                  <span className={`px-2 py-0.5 rounded-full text-xs border ${getSentimentStyle(detail.sentiment)}`}>
                    {detail.sentiment}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-gray-500">Confidence</span>
                  <span className="text-gray-200 font-mono">{(detail.confidence * 100).toFixed(1)}%</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-gray-500">Date</span>
                  <span className="text-gray-200">{new Date(detail.created_at).toLocaleString()}</span>
                </div>
                {detail.input_preview && (
                  <div>
                    <span className="text-gray-500 block mb-1">Input Preview</span>
                    <p className="text-gray-300 bg-white/5 rounded-lg p-3">{detail.input_preview}</p>
                  </div>
                )}
                {detail.sub_results && detail.sub_results.length > 0 && (
                  <div>
                    <span className="text-gray-500 block mb-1">Sub-modality Results</span>
                    <div className="space-y-1">
                      {detail.sub_results.map((sr, i) => (
                        <div key={i} className="flex justify-between bg-white/5 rounded-lg px-3 py-2">
                          <span className="capitalize text-gray-300">{sr.modality}</span>
                          <span className={`px-2 py-0.5 rounded-full text-xs border ${getSentimentStyle(sr.sentiment)}`}>
                            {sr.sentiment} ({(sr.confidence * 100).toFixed(1)}%)
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Correction UI */}
                <div className="mt-4 pt-4 border-t border-white/10">
                  <div className="flex items-center gap-2 mb-3">
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                    <span className="text-sm font-medium text-white">Was this correct?</span>
                    {correctionSaved && (
                      <motion.span
                        initial={{ opacity: 0, x: -10 }}
                        animate={{ opacity: 1, x: 0 }}
                        className="text-xs text-emerald-400 ml-auto"
                      >
                        ✓ Saved
                      </motion.span>
                    )}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {EMOTION_LABELS.map((label) => {
                      const isSelected = detail.user_corrected_label === label
                      return (
                        <button
                          key={label}
                          onClick={() => handleCorrection(detail.id, label)}
                          disabled={correcting}
                          className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all border ${
                            isSelected
                              ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40 ring-1 ring-emerald-500/30"
                              : "bg-white/5 text-gray-400 border-white/10 hover:bg-white/10 hover:text-white"
                          } ${correcting ? "opacity-50 cursor-not-allowed" : "cursor-pointer"}`}
                        >
                          {label}
                        </button>
                      )
                    })}
                  </div>
                  {detail.user_corrected_label && (
                    <p className="text-xs text-gray-500 mt-2">
                      Corrected label: <span className="text-emerald-400 font-medium">{detail.user_corrected_label}</span>
                    </p>
                  )}
                </div>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
