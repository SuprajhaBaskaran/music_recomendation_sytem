import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, PieChart, Pie, Cell,
} from "recharts";
import api, { LoginResponse, DashboardData } from "../api";

interface Props { user: LoginResponse; }

const CHART_STYLE = {
  backgroundColor: "#12121f",
  border: "1px solid #2a2a44",
  borderRadius: 12,
  padding: "16px",
};
const AXIS  = { fill: "#8888aa", fontSize: 10 };
const GRID  = { stroke: "#2a2a44", strokeDasharray: "3 3" };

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

  const rewardData = data.episodes!.map((e, i) => ({
    episode: e, reward: data.rewards![i], cumulative: data.cumulative_reward![i],
  }));
  const distData = data.episodes!.map((e, i) => ({
    episode: e, before: data.old_dists![i], after: data.new_dists![i],
  }));
  const genreData = Object.entries(data.genre_dist ?? {}).map(([name, value]) => ({ name, value }));
  const GENRE_COLORS = ["#6c63ff","#1abc9c","#f39c12","#e74c3c","#2d9cdb","#9b59b6","#27ae60","#e67e22"];

  return (
    <div className="p-8 max-w-6xl mx-auto animate-fade-in">
      <h1 className="text-3xl font-800 text-muted-white mb-1">📊 Dashboard</h1>
      <p className="text-sm text-muted mb-7">Session performance for {user.name}</p>

      {/* Summary metrics */}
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

      {/* Charts row 1 */}
      <div className="grid grid-cols-2 gap-5 mb-5">
        <div style={CHART_STYLE}>
          <div className="text-sm font-600 text-muted-white mb-3">Cumulative Reward</div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={rewardData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={{ background: "#1a1a2e", border: "1px solid #2a2a44", borderRadius: 8 }} />
              <Line type="monotone" dataKey="cumulative" stroke="#6c63ff" strokeWidth={2.5} dot={false} name="Cumulative" />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <div style={CHART_STYLE}>
          <div className="text-sm font-600 text-muted-white mb-3">Reward per Episode</div>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={rewardData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={{ background: "#1a1a2e", border: "1px solid #2a2a44", borderRadius: 8 }} />
              <Bar dataKey="reward" fill="#6c63ff" radius={[4, 4, 0, 0]} name="Reward" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Charts row 2 */}
      <div className="grid grid-cols-2 gap-5 mb-5">
        <div style={CHART_STYLE}>
          <div className="text-sm font-600 text-muted-white mb-3">Distance to Target</div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={distData}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="episode" tick={AXIS} />
              <YAxis tick={AXIS} />
              <Tooltip contentStyle={{ background: "#1a1a2e", border: "1px solid #2a2a44", borderRadius: 8 }} />
              <Legend wrapperStyle={{ fontSize: 11, color: "#8888aa" }} />
              <Line type="monotone" dataKey="before" stroke="#e74c3c" strokeWidth={2} dot={false} name="Before" />
              <Line type="monotone" dataKey="after"  stroke="#27ae60" strokeWidth={2} dot={false} name="After"  />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <div style={CHART_STYLE}>
          <div className="text-sm font-600 text-muted-white mb-3">Genre Distribution</div>
          <ResponsiveContainer width="100%" height={180}>
            <PieChart>
              <Pie data={genreData} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={70}>
                {genreData.map((_, i) => <Cell key={i} fill={GENRE_COLORS[i % GENRE_COLORS.length]} />)}
              </Pie>
              <Tooltip contentStyle={{ background: "#1a1a2e", border: "1px solid #2a2a44", borderRadius: 8 }} />
              <Legend wrapperStyle={{ fontSize: 10, color: "#8888aa" }} />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* SAC params */}
      {data.sac_params && (
        <div className="card p-5">
          <div className="section-title mb-3">SAC Hyperparameters</div>
          <div className="grid grid-cols-6 gap-3">
            {Object.entries(data.sac_params).map(([k, v]) => (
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
