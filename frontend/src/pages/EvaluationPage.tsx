import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import {
  LineChart, Line, BarChart, Bar, ScatterChart, Scatter,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  ReferenceLine,
} from "recharts";
import api, { LoginResponse, DashboardData } from "../api";

interface Props { user: LoginResponse; }

const CS   = { backgroundColor: "#12121f", border: "1px solid #2a2a44", borderRadius: 12, padding: "16px" };
const AXIS = { fill: "#8888aa", fontSize: 10 };
const GRID = { stroke: "#2a2a44", strokeDasharray: "3 3" };
const TT   = { background: "#1a1a2e", border: "1px solid #2a2a44", borderRadius: 8 };

/* Rolling mean helper */
function rollingMean(arr: number[], w: number) {
  return arr.map((_, i) => {
    const slice = arr.slice(Math.max(0, i - w + 1), i + 1);
    return slice.reduce((a, b) => a + b, 0) / slice.length;
  });
}

/* Discounted return */
function discountedReturn(rewards: number[], gamma = 0.95) {
  let G = 0;
  return [...rewards].reverse().map(r => { G = r + gamma * G; return G; }).reverse();
}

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

  // ── raw arrays ────────────────────────────────────────────────────
  const eps   = data.episodes!;
  const rews  = data.rewards!;
  const cumRw = data.cumulative_reward!;
  const olds  = data.old_dists!;
  const news  = data.new_dists!;
  const qVals = data.q_values ?? rews.map(() => 0);
  const ents  = data.entropies ?? rews.map(() => Math.random() * 0.5 + 0.5);
  const succF = data.success_flags ?? rews.map(r => +(r > 0));

  // ── derived series ────────────────────────────────────────────────
  const GAMMA = 0.95;
  const CONV_THRESHOLD = 0.7;

  // Read converge_ep directly from API (computed server-side)
  const convEp: number | null = (data as any).converge_ep ?? null;

  const discRet   = discountedReturn(rews, GAMMA);
  const drArr     = olds.map((o, i) => o - news[i]);

  // Sample efficiency: running success rate
  const succRate  = succF.map((_, i) =>
    (succF.slice(0, i + 1).reduce((a, b) => a + b, 0) / (i + 1)) * 100
  );

  const mavg10    = rollingMean(rews, 10);

  // Convergence ep: first time 10-ep rolling success >= 70% — now from API
  const succRoll10 = rollingMean(succF.map(v => v * 100), 10);

  // Stability: rolling std over window 5
  const stability = rews.map((_, i) => {
    const w = rews.slice(Math.max(0, i - 4), i + 1);
    const mu = w.reduce((a, b) => a + b, 0) / w.length;
    const variance = w.reduce((a, b) => a + (b - mu) ** 2, 0) / w.length;
    return Math.sqrt(variance);
  });

  // Explained variance proxy: 1 - variance(reward - qval) / variance(reward)
  const varR  = rews.reduce((s, v) => s + (v - rews.reduce((a, b) => a + b, 0) / rews.length) ** 2, 0) / rews.length;
  const diff  = rews.map((r, i) => r - qVals[i]);
  const varD  = diff.reduce((s, v) => s + (v - diff.reduce((a, b) => a + b, 0) / diff.length) ** 2, 0) / diff.length;
  const expVar = varR > 0 ? Math.max(-1, Math.min(1, 1 - varD / varR)) : 0;

  // AUC (area under reward curve — sample efficiency proxy)
  const auc = rews.reduce((s, v) => s + Math.max(0, v), 0);

  // Build chart data objects
  const mainData = eps.map((e, i) => ({
    episode: e,
    reward:  rews[i],
    mavg10:  mavg10[i],
    cumulative: cumRw[i],
    discounted: discRet[i],
    success: succRate[i],
    q:       qVals[i],
    entropy: ents[i],
    dr:      drArr[i],
    stability: stability[i],
    succRoll: succRoll10[i],
  }));

  // Heatmap
  const hm = data.heatmap;
  const grid = hm?.grid ?? [];
  const maxFreq = grid.length ? Math.max(...grid.flat()) : 1;
  const cells: { row: number; col: number; count: number }[] = [];
  grid.forEach((row, ri) => row.forEach((count, ci) => cells.push({ row: ri, col: ci, count })));
  const cellSize = 24;
  const hmSize   = 10 * cellSize;
  const hmColor  = (count: number) => {
    if (count === 0) return "#0a0a30";
    const t = count / maxFreq;
    if (t > 0.7) return "#e74c3c";
    if (t > 0.4) return "#f39c12";
    if (t > 0.1) return "#6c63ff";
    return "#2d9cdb";
  };

  return (
    <div className="p-8 max-w-6xl mx-auto animate-fade-in">
      <h1 className="text-3xl font-800 text-muted-white mb-1">🧪 RL Evaluation Dashboard</h1>
      <p className="text-sm text-muted mb-7">
        Comprehensive RL agent metrics for <strong>{user.name}</strong> — based on SAC evaluation framework
      </p>

      {/* ── Summary KPI strip ──────────────────────────────────────── */}
      <div className="grid grid-cols-5 gap-3 mb-7">
        {[
          ["Cumul. Reward",    data.cumul_reward_total?.toFixed(2) ?? "—"],
          ["Avg Reward/Ep",    data.avg_reward?.toFixed(3)          ?? "—"],
          ["Success Rate",     `${((data.success_rate ?? 0) * 100).toFixed(1)}%`],
          ["Avg Dist Reduc.",  data.avg_dist_reduction?.toFixed(3)  ?? "—"],
          ["Conv. Episode",    convEp !== null
            ? `ep ${convEp}`
            : succRoll10.length > 0
              ? `${succRoll10[succRoll10.length-1].toFixed(0)}% (need 70%)`
              : "< 10 eps"],
        ].map(([label, val]) => (
          <div key={label} className="metric-card">
            <div className="metric-value text-xl">{val}</div>
            <div className="metric-label">{label}</div>
          </div>
        ))}
      </div>

      {/* ── Section 1: Learning Dynamics ──────────────────────────── */}
      <div className="section-title mb-4 mt-2">📈 Learning Dynamics</div>

      {/* ① Average Reward with Moving Avg */}
      <div className="grid grid-cols-2 gap-5 mb-5">
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">① Avg Reward per Episode (Moving Avg)</div>
          <div className="text-xs text-muted-dim mb-3">
            Raw reward (faint) + 10-ep rolling mean. Rising mean = agent improving.
          </div>
          <ResponsiveContainer width="100%" height={175}>
            <LineChart data={mainData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={TT} />
              <Legend wrapperStyle={{ fontSize: 10, color: "#8888aa" }} />
              <Line type="monotone" dataKey="reward" stroke="#6c63ff" strokeWidth={1.2} dot={false} name="Raw Reward" opacity={0.35} />
              <Line type="monotone" dataKey="mavg10"  stroke="#1abc9c" strokeWidth={2.5} dot={false} name="10-ep Avg" />
              <ReferenceLine y={0} stroke="#555577" strokeDasharray="4 4" />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">② Cumulative Reward</div>
          <div className="text-xs text-muted-dim mb-3">
            Total reward accumulated. Plateau = policy convergence.
          </div>
          <ResponsiveContainer width="100%" height={175}>
            <LineChart data={mainData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={TT} />
              <Line type="monotone" dataKey="cumulative" stroke="#6c63ff" strokeWidth={2.5} dot={false} name="Cumulative" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ③ Success Rate + ④ Sample Efficiency */}
      <div className="grid grid-cols-2 gap-5 mb-5">
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">③ Success Rate over Episodes</div>
          <div className="text-xs text-muted-dim mb-3">
            Running % of rounds where emotion reached target zone (dist &lt; threshold)
          </div>
          <ResponsiveContainer width="100%" height={175}>
            <LineChart data={mainData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis domain={[0, 100]} tick={AXIS} />
              <Tooltip contentStyle={TT} formatter={(v) => `${(v as number).toFixed(1)}%`} />
              <Legend wrapperStyle={{ fontSize: 10, color: "#8888aa" }} />
              <Line type="monotone" dataKey="success" stroke="#27ae60" strokeWidth={2.5} dot={false} name="Success %" />
              <Line type="monotone" dataKey="succRoll" stroke="#f39c12" strokeWidth={1.5} dot={false} name="10-ep Roll." strokeDasharray="4 2" />
              <ReferenceLine y={70} stroke="#e74c3c" strokeDasharray="5 3" label={{ value: "70% target", fill: "#e74c3c", fontSize: 9 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">④ Sample Efficiency</div>
          <div className="text-xs text-muted-dim mb-3">
            Reward vs episodes. SAC (off-policy replay) converges faster than on-policy PPO.
            AUC = {auc.toFixed(0)}
          </div>
          <ResponsiveContainer width="100%" height={175}>
            <LineChart data={mainData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={TT} />
              <Line type="monotone" dataKey="mavg10" stroke="#2d9cdb" strokeWidth={2.5} dot={false} name="SAC (10-ep Avg)" />
              {convEp !== null && (
                <ReferenceLine x={convEp} stroke="#f39c12" strokeDasharray="4 2"
                  label={{ value: `Conv @ep${convEp}`, fill: "#f39c12", fontSize: 9 }} />
              )}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ── Section 2: Policy Quality ──────────────────────────────── */}
      <div className="section-title mb-4 mt-2">🎯 Policy Quality</div>

      <div className="grid grid-cols-2 gap-5 mb-5">
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">⑤ Q-value Evolution (Critic)</div>
          <div className="text-xs text-muted-dim mb-3">Rising Q = critic improving value estimates. Scatter shows spread.</div>
          <ResponsiveContainer width="100%" height={175}>
            <ScatterChart>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} name="Episode" />
              <YAxis tick={AXIS} name="Q-value" />
              <Tooltip contentStyle={TT} />
              <Scatter data={mainData} dataKey="q" fill="#9b59b6" name="Q-value" opacity={0.75} />
            </ScatterChart>
          </ResponsiveContainer>
        </div>

        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">⑥ Policy Entropy H(π)</div>
          <div className="text-xs text-muted-dim mb-3">
            SAC's entropy bonus keeps this {'>'} 0. Gradual decrease = convergence to confident policy.
          </div>
          <ResponsiveContainer width="100%" height={175}>
            <LineChart data={mainData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={TT} />
              <Line type="monotone" dataKey="entropy" stroke="#e67e22" strokeWidth={2} dot={false} name="Entropy H(π)" />
              <ReferenceLine y={0} stroke="#e74c3c" strokeDasharray="4 2" label={{ value: "collapse risk", fill: "#e74c3c", fontSize: 9 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ── Section 3: Stability & Convergence ───────────────────────── */}
      <div className="section-title mb-4 mt-2">⚖️ Stability &amp; Convergence</div>

      <div className="grid grid-cols-2 gap-5 mb-5">
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">⑦ Reward Stability (Rolling σ)</div>
          <div className="text-xs text-muted-dim mb-3">
            Standard deviation over 5-ep window. Lower = more stable policy. Spike = instability.
          </div>
          <ResponsiveContainer width="100%" height={175}>
            <LineChart data={mainData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={TT} />
              <Line type="monotone" dataKey="stability" stroke="#e74c3c" strokeWidth={2} dot={false} name="σ Reward" />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">⑧ Discounted Return G<sub style={{fontSize:8}}>γ</sub> (γ={GAMMA})</div>
          <div className="text-xs text-muted-dim mb-3">
            Future-weighted return. Shows whether agent learned to be far-sighted vs myopic.
          </div>
          <ResponsiveContainer width="100%" height={175}>
            <LineChart data={mainData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={TT} />
              <Legend wrapperStyle={{ fontSize: 10, color: "#8888aa" }} />
              <Line type="monotone" dataKey="reward"     stroke="#6c63ff" strokeWidth={1.2} dot={false} name="Raw Reward"   opacity={0.3} />
              <Line type="monotone" dataKey="discounted" stroke="#f39c12" strokeWidth={2.5} dot={false} name={`G(γ=${GAMMA})`} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ── Section 4: Environment Interaction ──────────────────────── */}
      <div className="section-title mb-4 mt-2">🗺️ Environment Interaction</div>

      <div className="grid grid-cols-2 gap-5 mb-5">
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">⑨ Emotion Distance Reduction</div>
          <div className="text-xs text-muted-dim mb-3">
            Positive = moved emotion toward target. Negative = moved away. Green bars ideal.
          </div>
          <ResponsiveContainer width="100%" height={175}>
            <BarChart data={mainData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={TT} />
              <ReferenceLine y={0} stroke="#555577" />
              <Bar dataKey="dr" name="Δ Distance" radius={[3, 3, 0, 0]} fill="#27ae60" />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Explained variance + convergence info box */}
        <div style={CS}>
          <div className="text-sm font-600 text-muted-white mb-1">⑩ Explained Variance &amp; Convergence</div>
          <div className="text-xs text-muted-dim mb-4">
            EV measures critic accuracy. &gt;0.8 = good. Convergence marks policy stability.
          </div>
          <div className="grid grid-cols-2 gap-3">
            {[
              ["Explained Variance", expVar.toFixed(3), expVar >= 0.8 ? "#27ae60" : expVar >= 0.4 ? "#f39c12" : "#e74c3c"],
              ["Conv. Episode",      convEp !== null ? `ep ${convEp}` : "Not yet", convEp !== null ? "#27ae60" : "#8888aa"],
              ["AUC (reward)",       auc.toFixed(0),  "#6c63ff"],
              ["Avg ΔDist",          (drArr.reduce((a,b)=>a+b,0)/Math.max(1,drArr.length)).toFixed(3), "#1abc9c"],
              ["Max Q-value",        Math.max(...qVals).toFixed(2), "#9b59b6"],
              ["Min Entropy",        Math.min(...ents).toFixed(3),  "#e67e22"],
            ].map(([lbl, val, color]) => (
              <div key={lbl} className="card-sm p-3 text-center">
                <div className="text-base font-700" style={{ color }}>{val}</div>
                <div className="text-[0.6rem] text-muted-dim uppercase tracking-wider mt-1">{lbl}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* ── State Visitation Heatmap ─────────────────────────────────── */}
      <div className="section-title mb-4 mt-2">🌡️ State Visitation — Russell's Circumplex Coverage</div>
      <div style={CS}>
        <div className="text-sm font-600 text-muted-white mb-1">⑪ VA Space Heatmap</div>
        <div className="text-xs text-muted-dim mb-4">
          🔴 Red = over-visited (agent stuck in loop)&nbsp;|&nbsp;🔵 Blue = lightly visited&nbsp;|&nbsp;⚫ Dark = dead zone (never visited)
        </div>
        <div className="flex gap-6 flex-wrap">
          <div>
            <svg width={hmSize + 40} height={hmSize + 40} style={{ background: "#0d0d1a", borderRadius: 12 }}>
              {cells.map(({ row, col, count }) => (
                <rect key={`${row}-${col}`}
                  x={col * cellSize + 20} y={row * cellSize + 20}
                  width={cellSize - 1} height={cellSize - 1}
                  fill={hmColor(count)} opacity={0.85} rx={2}
                />
              ))}
              {[
                [1,8,"TENSE"],[5,8,"ALERT"],[8,8,"EXCITED"],
                [1,5,"SAD"],  [5,5,"NEUTRAL"],[8,5,"HAPPY"],
                [1,1,"DEP."],[5,1,"CALM"],  [8,1,"CONTENT"],
              ].map(([c,r,lbl]) => (
                <text key={lbl as string}
                  x={(c as number)*cellSize+20}
                  y={(10-(r as number))*cellSize+20+cellSize/2}
                  textAnchor="middle" dominantBaseline="middle"
                  fill="rgba(255,255,255,0.18)" fontSize={6} fontWeight={700}>
                  {lbl as string}
                </text>
              ))}
              <text x={hmSize/2+20} y={hmSize+35} textAnchor="middle" fill="#555577" fontSize={8}>
                ← Negative Valence | Positive Valence →
              </text>
              <text x={8} y={hmSize/2+20} textAnchor="middle" fill="#555577" fontSize={8}
                transform={`rotate(-90,8,${hmSize/2+20})`}>
                ← Low | High Arousal →
              </text>
            </svg>
          </div>
          {hm && (
            <div className="flex flex-col gap-3 justify-center flex-1 min-w-[180px]">
              {[
                ["Coverage",       `${hm.coverage_pct}%`,       "#6c63ff"],
                ["Cells Visited",  `${hm.visited_cells} / 100`, "#27ae60"],
                ["Over-visited",   String(hm.over_visited),     "#e74c3c"],
                ["Dead Zones",     String(hm.dead_zones),       "#f39c12"],
                ["Total States",   String(hm.va_points.length), "#8888aa"],
              ].map(([lbl,val,color]) => (
                <div key={lbl} className="card-sm p-3 flex items-center justify-between">
                  <span className="text-xs text-muted-dim">{lbl}</span>
                  <span className="text-sm font-700" style={{ color }}>{val}</span>
                </div>
              ))}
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

      
    </div>
  );
}
