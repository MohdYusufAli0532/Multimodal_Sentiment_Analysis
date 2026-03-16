import { useEffect, useState } from "react"
import { motion } from "framer-motion"
import {
  PieChart,
  Pie,
  Cell,
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts"
import { TrendingUp, Activity, Target, BarChart3 } from "lucide-react"
import {
  fetchSummary,
  fetchTrends,
  type AnalyticsSummary,
  type TrendPoint,
} from "@/api/client"

const COLORS = [
  "#34d399", // emerald
  "#f87171", // rose
  "#94a3b8", // slate
  "#fbbf24", // amber
  "#60a5fa", // blue
  "#a78bfa", // violet
  "#22d3ee", // cyan
  "#fb923c", // orange
]

const TREND_COLORS = {
  positive: "#34d399",
  negative: "#f87171",
  neutral: "#94a3b8",
}

function StatCard({
  icon: Icon,
  label,
  value,
  sub,
}: {
  icon: any
  label: string
  value: string | number
  sub?: string
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className="flex items-center gap-4 p-5 rounded-xl bg-white/[0.03] border border-white/10"
    >
      <div className="h-10 w-10 rounded-lg bg-primary/10 flex items-center justify-center">
        <Icon className="h-5 w-5 text-primary" />
      </div>
      <div>
        <p className="text-xs text-gray-500 uppercase tracking-wider">{label}</p>
        <p className="text-xl font-bold text-white">{value}</p>
        {sub && <p className="text-xs text-gray-500 mt-0.5">{sub}</p>}
      </div>
    </motion.div>
  )
}

export default function AnalyticsPage() {
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null)
  const [trends, setTrends] = useState<TrendPoint[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    (async () => {
      setLoading(true)
      try {
        const [s, t] = await Promise.all([fetchSummary(), fetchTrends(30)])
        setSummary(s)
        setTrends(t)
      } catch (e) {
        console.error(e)
      } finally {
        setLoading(false)
      }
    })()
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64 text-gray-500 text-sm">
        Loading analytics…
      </div>
    )
  }

  if (!summary) {
    return (
      <div className="flex items-center justify-center h-64 text-gray-500 text-sm">
        No data available yet. Run some analyses first!
      </div>
    )
  }

  const topSentiment =
    summary.sentiment_distribution.length > 0
      ? [...summary.sentiment_distribution].sort((a, b) => b.count - a.count)[0].sentiment
      : "N/A"

  return (
    <div className="flex flex-col gap-8 max-w-5xl mx-auto w-full pt-10 pb-20">
      <div>
        <h1 className="text-2xl font-bold text-white">Analytics Dashboard</h1>
        <p className="text-sm text-gray-400 mt-1">Insights from your sentiment analyses</p>
      </div>

      {/* Stat Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          icon={BarChart3}
          label="Total Analyses"
          value={summary.total_analyses}
        />
        <StatCard
          icon={Target}
          label="Avg Confidence"
          value={`${(summary.avg_confidence * 100).toFixed(1)}%`}
        />
        <StatCard
          icon={Activity}
          label="Top Sentiment"
          value={topSentiment}
        />
        <StatCard
          icon={TrendingUp}
          label="Modalities Used"
          value={summary.modality_distribution.length}
        />
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Sentiment Pie */}
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="p-5 rounded-xl bg-white/[0.03] border border-white/10"
        >
          <h2 className="text-sm font-semibold text-gray-300 mb-4">Sentiment Distribution</h2>
          {summary.sentiment_distribution.length === 0 ? (
            <p className="text-gray-500 text-sm text-center py-10">No data</p>
          ) : (
            <ResponsiveContainer width="100%" height={260}>
              <PieChart>
                <Pie
                  data={summary.sentiment_distribution}
                  dataKey="count"
                  nameKey="sentiment"
                  cx="50%"
                  cy="50%"
                  outerRadius={90}
                  innerRadius={50}
                  strokeWidth={0}
                  label={({ sentiment, percent }) =>
                    `${sentiment} ${(percent * 100).toFixed(0)}%`
                  }
                  labelLine={false}
                >
                  {summary.sentiment_distribution.map((_, i) => (
                    <Cell key={i} fill={COLORS[i % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{
                    background: "#1e293b",
                    border: "1px solid rgba(255,255,255,0.1)",
                    borderRadius: "8px",
                    color: "#e2e8f0",
                  }}
                />
              </PieChart>
            </ResponsiveContainer>
          )}
        </motion.div>

        {/* Modality Bar */}
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
          className="p-5 rounded-xl bg-white/[0.03] border border-white/10"
        >
          <h2 className="text-sm font-semibold text-gray-300 mb-4">By Modality</h2>
          {summary.modality_distribution.length === 0 ? (
            <p className="text-gray-500 text-sm text-center py-10">No data</p>
          ) : (
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={summary.modality_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis dataKey="modality" tick={{ fill: "#94a3b8", fontSize: 12 }} />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 12 }} />
                <Tooltip
                  contentStyle={{
                    background: "#1e293b",
                    border: "1px solid rgba(255,255,255,0.1)",
                    borderRadius: "8px",
                    color: "#e2e8f0",
                  }}
                />
                <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                  {summary.modality_distribution.map((_, i) => (
                    <Cell key={i} fill={COLORS[i % COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </motion.div>
      </div>

      {/* Trends Line */}
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.3 }}
        className="p-5 rounded-xl bg-white/[0.03] border border-white/10"
      >
        <h2 className="text-sm font-semibold text-gray-300 mb-4">Daily Trends (Last 30 Days)</h2>
        {trends.length === 0 ? (
          <p className="text-gray-500 text-sm text-center py-10">Not enough data for trends yet</p>
        ) : (
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={trends}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
              <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 11 }} />
              <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
              <Tooltip
                contentStyle={{
                  background: "#1e293b",
                  border: "1px solid rgba(255,255,255,0.1)",
                  borderRadius: "8px",
                  color: "#e2e8f0",
                }}
              />
              <Legend />
              <Line
                type="monotone"
                dataKey="positive"
                stroke={TREND_COLORS.positive}
                strokeWidth={2}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="negative"
                stroke={TREND_COLORS.negative}
                strokeWidth={2}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="neutral"
                stroke={TREND_COLORS.neutral}
                strokeWidth={2}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        )}
      </motion.div>
    </div>
  )
}
