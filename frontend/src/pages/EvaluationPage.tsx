import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import {
  LineChart, Line, BarChart, Bar, ScatterChart, Scatter,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from "recharts";
import api, { LoginResponse, DashboardData } from "../api";

interface Props { user: LoginResponse; }

const CS = {
  backgroundColor: "#12121f", border: "1px solid #2a2a44",
  borderRadius: 12, padding: "16px",
};
const AXIS = { fill: "#8888aa", fontSize: 10 };
const GRID = { stroke: "#2a2a44", strokeDasharray: "3 3" };

export default function EvaluationPage({ user }: Props) {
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
      <p className="text-muted mt-20">No evaluation data yet. Run a few recommendation rounds first.</p>
    </div>
  );

  const n = data.n!;
  const eps = data.episodes!;
  const qData  = eps.map((e, i) => ({ episode: e, q: data.q_values![i],  entropy: data.entropies![i] }));
  const drData = eps.map((e, i) => ({ episode: e, dr: (data.old_dists![i] - data.new_dists![i]) }));
  const successData = eps.map((e, i) => ({
    episode: e,
    rate: (data.success_flags!.slice(0, i + 1).reduce((a, b) => a + b, 0) / (i + 1)) * 100,
  }));

  // ── Heatmap ─────────────────────────────────────────────────
  const hm = data.heatmap;
  const grid = hm?.grid ?? [];
  const maxFreq = grid.length ? Math.max(...grid.flat()) : 1;
  const cells: { row: number; col: number; count: number }[] = [];
  grid.forEach((row, ri) =>
    row.forEach((count, ci) => cells.push({ row: ri, col: ci, count }))
  );
  const cellSize = 24;
  const hmSize   = 10 * cellSize;

  const hmColor = (count: number) => {
    if (count === 0) return "#0a0a30";
    const t = count / maxFreq;
    if (t > 0.7) return "#e74c3c";
    if (t > 0.4) return "#f39c12";
    if (t > 0.1) return "#6c63ff";
    return "#2d9cdb";
  };

  return (
    <div className="p-8 max-w-6xl mx-auto animate-fade-in">
      <h1 className="text-3xl font-800 text-muted-white mb-1">🧪 RL Agent Evaluation</h1>
      <p className="text-sm text-muted mb-7">
        9 metrics evaluating the SAC agent's learning quality for {user.name}
      </p>

      {/* Summary cards */}
      <div className="grid grid-cols-4 gap-3 mb-7">
        {[
          ["Cumul. Reward",    data.cumul_reward_total?.toFixed(3) ?? "—"],
          ["Avg Reward/Step",  data.avg_reward?.toFixed(3)          ?? "—"],
          ["Success Rate",     `${((data.success_rate ?? 0) * 100).toFixed(1)}%`],
          ["Avg Dist Reduc.",  data.avg_dist_reduction?.toFixed(3)  ?? "—"],
        ].map(([label, val]) => (
          <div key={label} className="metric-card">
            <div className="metric-value text-xl">{val}</div>
            <div className="metric-label">{label}</div>
          </div>
        ))}
      </div>

      {/* Metrics 1+2 */}
      <div className="grid grid-cols-2 gap-5 mb-5">
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">① Cumulative Reward</div>
          <div className="text-xs text-muted-dim mb-3">Rising curve = successful long-term reward maximisation</div>
          <ResponsiveContainer width="100%" height={160}>
            <LineChart data={data.episodes!.map((e, i) => ({ e, r: data.cumulative_reward![i] }))}>
              <CartesianGrid {...GRID} /><XAxis dataKey="e" tick={AXIS} /><YAxis tick={AXIS} />
              <Tooltip contentStyle={{ background: "#1a1a2e", border: "1px solid #2a2a44", borderRadius: 8 }} />
              <Line type="monotone" dataKey="r" stroke="#6c63ff" strokeWidth={2.5} dot={false} name="Cumul." />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">② Success Rate over Episodes</div>
          <div className="text-xs text-muted-dim mb-3">% of rounds where emotion reached target zone</div>
          <ResponsiveContainer width="100%" height={160}>
            <LineChart data={successData}>
              <CartesianGrid {...GRID} /><XAxis dataKey="episode" tick={AXIS} /><YAxis tick={AXIS} domain={[0,100]} />
              <Tooltip contentStyle={{ background: "#1a1a2e", border: "1px solid #2a2a44", borderRadius: 8 }} formatter={(v) => `${(v as number).toFixed(1)}%`} />
              <Line type="monotone" dataKey="rate" stroke="#27ae60" strokeWidth={2.5} dot={false} name="Success %" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Metrics 3+4 */}
      <div className="grid grid-cols-2 gap-5 mb-5">
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">③ Q-value Evolution</div>
          <div className="text-xs text-muted-dim mb-3">Rising Q = critic improving value estimates</div>
          <ResponsiveContainer width="100%" height={160}>
            <ScatterChart>
              <CartesianGrid {...GRID} /><XAxis dataKey="episode" tick={AXIS} /><YAxis tick={AXIS} />
              <Tooltip contentStyle={{ background: "#1a1a2e", border: "1px solid #2a2a44", borderRadius: 8 }} />
              <Scatter data={qData} dataKey="q" fill="#9b59b6" name="Q-value" />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">④ Policy Entropy</div>
          <div className="text-xs text-muted-dim mb-3">SAC keeps entropy &gt; 0 to balance exploration/exploitation</div>
          <ResponsiveContainer width="100%" height={160}>
            <LineChart data={qData}>
              <CartesianGrid {...GRID} /><XAxis dataKey="episode" tick={AXIS} /><YAxis tick={AXIS} />
              <Tooltip contentStyle={{ background: "#1a1a2e", border: "1px solid #2a2a44", borderRadius: 8 }} />
              <Line type="monotone" dataKey="entropy" stroke="#e67e22" strokeWidth={2} dot={false} name="Entropy H(π)" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Metric 5 — Distance reduction */}
      <div className="mb-5" style={CS}>
        <div className="text-sm font-600 text-muted-white mb-1">⑤ Emotion Distance Reduction Rate</div>
        <div className="text-xs text-muted-dim mb-3">
          Green = agent moved emotion closer to target. Red = moved away.
        </div>
        <ResponsiveContainer width="100%" height={160}>
          <BarChart data={drData}>
            <CartesianGrid {...GRID} /><XAxis dataKey="episode" tick={AXIS} /><YAxis tick={AXIS} />
            <Tooltip contentStyle={{ background: "#1a1a2e", border: "1px solid #2a2a44", borderRadius: 8 }} />
            <Bar dataKey="dr" name="Δ Distance" radius={[3, 3, 0, 0]}
              fill="#27ae60"
              label={false}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Metric 9 — State Visitation Heatmap */}
      <div style={CS}>
        <div className="text-sm font-600 text-muted-white mb-1">⑨ State Visitation Heatmap — VA Space Coverage</div>
        <div className="text-xs text-muted-dim mb-4">
          🔴 Red = over-visited (agent stuck in loop) &nbsp;|&nbsp; 🔵 Dark = dead zone (never visited)
        </div>

        <div className="flex gap-6 flex-wrap">
          {/* SVG Heatmap */}
          <div>
            <svg width={hmSize + 40} height={hmSize + 40}
              style={{ background: "#0d0d1a", borderRadius: 12 }}>
              {/* Grid cells */}
              {cells.map(({ row, col, count }) => (
                <rect key={`${row}-${col}`}
                  x={col * cellSize + 20} y={row * cellSize + 20}
                  width={cellSize - 1} height={cellSize - 1}
                  fill={hmColor(count)}
                  opacity={0.85}
                  rx={2}
                />
              ))}
              {/* Zone labels overlaid */}
              {[
                [1, 8, "TENSE"], [5, 8, "ALERT"], [8, 8, "EXCITED"],
                [1, 5, "SAD"],   [5, 5, "NEUTRAL"],[8, 5, "HAPPY"],
                [1, 1, "DEP."], [5, 1, "CALM"],  [8, 1, "CONTENT"],
              ].map(([c, r, lbl]) => (
                <text key={lbl as string}
                  x={((c as number) * cellSize) + 20}
                  y={((10 - (r as number)) * cellSize) + 20 + cellSize / 2}
                  textAnchor="middle" dominantBaseline="middle"
                  fill="rgba(255,255,255,0.18)" fontSize={6} fontWeight={700}>
                  {lbl as string}
                </text>
              ))}
              {/* Axis labels */}
              <text x={hmSize / 2 + 20} y={hmSize + 35} textAnchor="middle" fill="#555577" fontSize={8}>
                ← Negative Valence | Positive Valence →
              </text>
              <text x={8} y={hmSize / 2 + 20} textAnchor="middle" fill="#555577" fontSize={8}
                transform={`rotate(-90, 8, ${hmSize / 2 + 20})`}>
                ← Low | High Arousal →
              </text>
            </svg>
          </div>

          {/* Coverage stats */}
          {hm && (
            <div className="flex flex-col gap-3 justify-center flex-1 min-w-[180px]">
              {[
                ["Coverage",       `${hm.coverage_pct}%`,      "#6c63ff"],
                ["Cells Visited",  `${hm.visited_cells} / 100`, "#27ae60"],
                ["Over-visited",   String(hm.over_visited),     "#e74c3c"],
                ["Dead Zones",     String(hm.dead_zones),       "#f39c12"],
                ["Total States",   String(hm.va_points.length), "#8888aa"],
              ].map(([lbl, val, color]) => (
                <div key={lbl} className="card-sm p-3 flex items-center justify-between">
                  <span className="text-xs text-muted-dim">{lbl}</span>
                  <span className="text-sm font-700" style={{ color }}>{val}</span>
                </div>
              ))}
              {/* Badge */}
              <div className={`rounded-xl border p-3 text-center text-sm font-700 ${
                hm.coverage_pct >= 60 ? "border-accent-green/30 bg-accent-green/10 text-accent-green"
                : hm.coverage_pct >= 30 ? "border-accent-amber/30 bg-accent-amber/10 text-accent-amber"
                : "border-accent-red/30 bg-accent-red/10 text-accent-red"
              }`}>
                {hm.coverage_pct >= 60 ? "✅ Good Coverage"
                : hm.coverage_pct >= 30 ? "⚠️ Partial Coverage"
                : "❌ Poor Coverage — needs more exploration"}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Legend */}
      <div className="mt-5 card p-5">
        <div className="section-title mb-3">Metric Interpretation Guide</div>
        <div className="grid grid-cols-2 gap-x-8 gap-y-2 text-xs text-muted">
          {[
            ["① Cumulative Reward",     "Should rise monotonically. Plateau = convergence."],
            ["② Success Rate",          "% reaching target emotion. Should grow over episodes."],
            ["③ Q-value Evolution",     "Rising Q = critic improving its value predictions."],
            ["④ Policy Entropy",        "SAC keeps this > 0 to balance exploration/exploitation."],
            ["⑤ Dist Reduction Rate",  "Positive bars = agent moving emotion toward target."],
            ["⑨ State Visitation",     "Red=stuck, Dark=unexplored. Goal: broad warm coverage."],
          ].map(([title, desc]) => (
            <div key={title}>
              <span className="font-600 text-muted-bright">{title}</span>
              {" — "}{desc}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
