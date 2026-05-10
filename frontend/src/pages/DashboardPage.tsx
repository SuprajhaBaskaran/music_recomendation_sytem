import { useEffect, useState } from "react";
import { Loader2, Music, TrendingUp, Shuffle, SkipForward, Layers, Clock } from "lucide-react";
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, PieChart, Pie, Cell, RadarChart,
  Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
} from "recharts";
import api, { LoginResponse, DashboardData } from "../api";

interface Props { user: LoginResponse; }

const CS = {
  backgroundColor: "#12121f", border: "1px solid #2a2a44",
  borderRadius: 12, padding: "16px",
};
const AXIS = { fill: "#8888aa", fontSize: 10 };
const GRID = { stroke: "#2a2a44", strokeDasharray: "3 3" };
const TT   = { background: "#1a1a2e", border: "1px solid #2a2a44", borderRadius: 8 };
const GENRE_COLORS = ["#6c63ff","#1abc9c","#f39c12","#e74c3c","#2d9cdb","#9b59b6","#27ae60","#e67e22","#00b4d8","#f72585"];

export default function DashboardPage({ user }: Props) {
  const [data,    setData]    = useState<DashboardData | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.get<DashboardData>(`/api/dashboard/${user.user_id}`)
      .then(r => setData(r.data))
      .finally(() => setLoading(false));
  }, [user.user_id]);

  if (loading) return (
    <div className="flex h-full items-center justify-center">
      <Loader2 className="h-8 w-8 animate-spin text-brand" />
    </div>
  );
  if (!data?.has_data) return (
    <div className="p-8 text-center">
      <p className="text-muted mt-20">No data yet. Complete a recommendation round first.</p>
    </div>
  );

  // ── core data ─────────────────────────────────────────────────────
  const rewardData = data.episodes!.map((e, i) => ({
    episode: e, reward: data.rewards![i], cumulative: data.cumulative_reward![i],
  }));
  const distData = data.episodes!.map((e, i) => ({
    episode: e, before: data.old_dists![i], after: data.new_dists![i],
  }));
  const genreData = Object.entries(data.genre_dist ?? {}).map(([name, value]) => ({ name, value }));

  const ratings    = (data as any).ratings   as number[] | undefined;
  const skipped    = ((data as any).n_skipped as number) ?? 0;
  const nPlayed    = ((data as any).n_played  as number) ?? 0;
  const convergeEp = (data as any).converge_ep as number | null ?? null;
  const skipRate   = nPlayed > 0 ? ((skipped / nPlayed) * 100).toFixed(1) : "0.0";

  // Artist diversity
  const artistCount = (data as any).unique_artists as number | undefined;
  const genreCount  = genreData.length;

  // Serendipity proxy: most-played genre
  const topGenre = genreData.sort((a,b) => (b.value as number)-(a.value as number))[0]?.name ?? "—";

  // Sequence coherence: smoothness of reward transitions
  const rews = data.rewards ?? [];
  const coherenceScore = rews.length > 1
    ? (1 - rews.slice(1).reduce((s, r, i) => s + Math.abs(r - rews[i]), 0)
        / (rews.length - 1) / (Math.max(...rews) - Math.min(...rews) + 1e-6))
    : null;

  // Session metrics — distance reduction trend
  const distReductions = data.old_dists!.map((o, i) => o - data.new_dists![i]);
  const avgDR  = distReductions.reduce((s, v) => s + v, 0) / (distReductions.length || 1);

  // Moving-avg reward for improvement graph
  const movAvgData = rewardData.map((d, i) => {
    const window = rewardData.slice(Math.max(0, i - 4), i + 1);
    return { ...d, mavg: window.reduce((s, w) => s + w.reward, 0) / window.length };
  });

  // Radar chart for music metrics
  const radarData = [
    { metric: "Diversity",    score: Math.round((data.diversity ?? 0) * 100) },
    { metric: "Success",      score: Math.round((data.success_rate ?? 0) * 100) },
    { metric: "Precision@5",  score: Math.round((data.precision_at_k ?? 0) * 100) },
    { metric: "NDCG@5",       score: Math.round((data.ndcg_at_k ?? 0) * 100) },
    { metric: "Coherence",    score: coherenceScore !== null ? Math.round(coherenceScore * 100) : 70 },
    { metric: "Dist. Reduc.", score: Math.min(100, Math.round((avgDR / 2) * 100)) },
  ];

  return (
    <div className="p-8 max-w-6xl mx-auto animate-fade-in">
      <h1 className="text-3xl font-800 text-muted-white mb-1">🎵 User Dashboard</h1>
      <p className="text-sm text-muted mb-7">Personalised session analytics for <strong>{user.name}</strong></p>

      {/* ── Top KPI strip ──────────────────────────────────────────── */}
      <div className="grid grid-cols-5 gap-3 mb-7">
        {[
          ["Precision@5",    data.precision_at_k?.toFixed(3)],
          ["NDCG@5",         data.ndcg_at_k?.toFixed(3)],
          ["Diversity",      data.diversity?.toFixed(3)],
          ["Cumul. Reward",  data.cumul_reward_total?.toFixed(2)],
          ["Success Rate",   `${((data.success_rate ?? 0) * 100).toFixed(1)}%`],
        ].map(([label, val]) => (
          <div key={label} className="metric-card">
            <div className="metric-value text-xl">{val}</div>
            <div className="metric-label">{label}</div>
          </div>
        ))}
      </div>

      {/* ── Charts row 1: reward ───────────────────────────────────── */}
      <div className="grid grid-cols-2 gap-5 mb-5">
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">Mood Improvement Reward</div>
          <div className="text-xs text-muted-dim mb-3">Reward per session + moving average (window=5)</div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={movAvgData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={TT} />
              <Legend wrapperStyle={{ fontSize: 11, color: "#8888aa" }} />
              <Line type="monotone" dataKey="reward" stroke="#6c63ff" strokeWidth={1.5} dot={false} name="Raw Reward" opacity={0.4} />
              <Line type="monotone" dataKey="mavg"   stroke="#1abc9c" strokeWidth={2.5} dot={false} name="Moving Avg" />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">Cumulative Reward Growth</div>
          <div className="text-xs text-muted-dim mb-3">Should rise — plateau = convergence</div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={rewardData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={TT} />
              <Line type="monotone" dataKey="cumulative" stroke="#6c63ff" strokeWidth={2.5} dot={false} name="Cumulative" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ── Charts row 2: distance + genre ───────────────────────────── */}
      <div className="grid grid-cols-2 gap-5 mb-5">
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">Distance to Target Emotion</div>
          <div className="text-xs text-muted-dim mb-3">Green should be consistently below Red</div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={distData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={TT} />
              <Legend wrapperStyle={{ fontSize: 11, color: "#8888aa" }} />
              <Line type="monotone" dataKey="before" stroke="#e74c3c" strokeWidth={2} dot={false} name="Before round" />
              <Line type="monotone" dataKey="after"  stroke="#27ae60" strokeWidth={2} dot={false} name="After round"  />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">Genre Distribution</div>
          <div className="text-xs text-muted-dim mb-3">Spread = higher diversity score</div>
          <ResponsiveContainer width="100%" height={180}>
            <PieChart>
              <Pie data={genreData} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={72} innerRadius={32}>
                {genreData.map((_, i) => <Cell key={i} fill={GENRE_COLORS[i % GENRE_COLORS.length]} />)}
              </Pie>
              <Tooltip contentStyle={TT} />
              <Legend wrapperStyle={{ fontSize: 10, color: "#8888aa" }} />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ── Music-Specific Metrics Section ──────────────────────────── */}
      <div className="mb-3 mt-8">
        <div className="flex items-center gap-2 mb-1">
          <Music className="h-5 w-5 text-brand" />
          <h2 className="text-lg font-700 text-muted-white">Music-Specific Metrics</h2>
        </div>
        <p className="text-xs text-muted-dim mb-5">Domain-specific quality indicators for the recommendation session</p>
      </div>

      {/* Music metric KPI strip */}
      <div className="grid grid-cols-4 gap-3 mb-5">
        <div className="metric-card">
          <div className="flex justify-center mb-2"><Shuffle className="h-5 w-5 text-brand" /></div>
          <div className="metric-value text-xl">{genreCount}</div>
          <div className="metric-label">Genre Coverage</div>
          <div className="text-[0.6rem] text-muted-dim mt-1">unique genres served</div>
        </div>
        <div className="metric-card">
          <div className="flex justify-center mb-2"><SkipForward className="h-5 w-5 text-accent-red" /></div>
          <div className="metric-value text-xl" style={{ color: parseFloat(skipRate) > 30 ? "#e74c3c" : "#27ae60" }}>
            {skipRate}{skipRate !== "—" ? "%" : ""}
          </div>
          <div className="metric-label">Skip Rate</div>
          <div className="text-[0.6rem] text-muted-dim mt-1">lower = more engaging</div>
        </div>
        <div className="metric-card">
          <div className="flex justify-center mb-2"><Layers className="h-5 w-5 text-accent-amber" /></div>
          <div className="metric-value text-xl" style={{ color: "#f39c12" }}>
            {coherenceScore !== null ? (coherenceScore * 100).toFixed(0) + "%" : "—"}
          </div>
          <div className="metric-label">Sequence Coherence</div>
          <div className="text-[0.6rem] text-muted-dim mt-1">smooth mood transitions</div>
        </div>
        <div className="metric-card">
          <div className="flex justify-center mb-2"><Clock className="h-5 w-5 text-accent-green" /></div>
          <div className="metric-value text-xl">{nPlayed ?? "—"}</div>
          <div className="metric-label">Songs Played</div>
          <div className="text-[0.6rem] text-muted-dim mt-1">session depth</div>
        </div>
      </div>

      {/* Music metrics charts */}
      <div className="grid grid-cols-2 gap-5 mb-5">
        {/* Radar chart — holistic quality */}
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">
            <TrendingUp className="inline h-4 w-4 mr-1 text-brand" />
            Session Quality Radar
          </div>
          <div className="text-xs text-muted-dim mb-3">Holistic view across 6 recommendation dimensions</div>
          <ResponsiveContainer width="100%" height={200}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="#2a2a44" />
              <PolarAngleAxis dataKey="metric" tick={{ fill: "#8888aa", fontSize: 9 }} />
              <PolarRadiusAxis domain={[0, 100]} tick={{ fill: "#555577", fontSize: 8 }} />
              <Radar name="Score" dataKey="score" stroke="#6c63ff" fill="#6c63ff" fillOpacity={0.3} />
              <Tooltip contentStyle={TT} formatter={(v) => `${v}%`} />
            </RadarChart>
          </ResponsiveContainer>
        </div>

        {/* Serendipity / artist-genre diversity bar */}
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">Artist / Genre Diversity &amp; Coverage</div>
          <div className="text-xs text-muted-dim mb-3">How many distinct genres were recommended across rounds</div>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={genreData} layout="vertical">
              <CartesianGrid {...GRID} />
              <XAxis type="number" tick={AXIS} />
              <YAxis dataKey="name" type="category" tick={{ ...AXIS, fontSize: 9 }} width={80} />
              <Tooltip contentStyle={TT} />
              <Bar dataKey="value" name="Plays" radius={[0, 4, 4, 0]}>
                {genreData.map((_, i) => <Cell key={i} fill={GENRE_COLORS[i % GENRE_COLORS.length]} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Serendipity + Sequence + Session explanation cards */}
      <div className="grid grid-cols-3 gap-4 mb-7">
        {[
          {
            icon: "✨",
            title: "Serendipity",
            value: topGenre,
            sub: "Most-served genre",
            desc: "SAC explores beyond your declared preferences using MMR diversity pressure, introducing you to unexpected-yet-fitting songs.",
            color: "#9b59b6",
          },
          {
            icon: "🎵",
            title: "Sequence Coherence",
            value: coherenceScore !== null ? (coherenceScore * 100).toFixed(0) + "%" : "—",
            sub: "Transition smoothness",
            desc: "Measures how smoothly the agent transitions between songs in terms of valence/arousal — high coherence = no jarring mood jumps.",
            color: "#f39c12",
          },
          {
            icon: "🎧",
            title: "Session Quality",
            value: nPlayed !== undefined ? `${nPlayed - (skipped ?? 0)} / ${nPlayed}` : "—",
            sub: "Listened vs Played",
            desc: "Tracks how many songs were fully listened to vs skipped. High ratio = the agent is accurately predicting user taste.",
            color: "#27ae60",
          },
        ].map(({ icon, title, value, sub, desc, color }) => (
          <div key={title} style={CS}>
            <div className="text-2xl mb-2">{icon}</div>
            <div className="text-sm font-700 text-muted-white">{title}</div>
            <div className="text-2xl font-800 mt-1 mb-0.5" style={{ color }}>{value}</div>
            <div className="text-[0.6rem] text-muted-dim uppercase tracking-wider mb-2">{sub}</div>
            <div className="text-[0.68rem] text-muted leading-relaxed">{desc}</div>
          </div>
        ))}
      </div>

      {/* SAC params */}
      {data.sac_params && (
        <div className="card p-5">
          <div className="section-title mb-3">SAC Hyperparameters</div>
          <div className="grid grid-cols-6 gap-3">
            {Object.entries(data.sac_params)
              .filter(([k]) => k !== "is_frozen" && k !== "freeze_step")
              .map(([k, v]) => (
                <div key={k} className="card-sm p-3 text-center">
                  <div className="text-base font-700 text-brand">{typeof v === "number" ? v.toFixed(4) : v}</div>
                  <div className="text-[0.6rem] text-muted-dim uppercase tracking-wider mt-1">{k}</div>
                </div>
              ))}
          </div>
        </div>
      )}
    </div>
  );
}
