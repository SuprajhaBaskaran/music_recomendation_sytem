import { useState } from "react";
import { Music, Sparkles, Brain, Target } from "lucide-react";
import api, { LoginResponse } from "../api";

interface Props { onLogin: (u: LoginResponse) => void; }

export default function LoginPage({ onLogin }: Props) {
  const [name,    setName]    = useState("");
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState("");

  const handleLogin = async () => {
    if (!name.trim()) { setError("Enter your name to continue"); return; }
    setLoading(true); setError("");
    try {
      const res = await api.post<LoginResponse>("/api/login", { name: name.trim() });
      onLogin(res.data);
    } catch {
      setError("Could not connect to server. Is the API running?");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col items-center justify-center px-6 py-12">
      {/* Hero */}
      <div className="mb-10 text-center animate-slide-up">
        <div className="mx-auto mb-5 flex h-20 w-20 items-center justify-center rounded-3xl bg-gradient-to-br from-brand to-brand-light shadow-brand">
          <Music className="h-10 w-10 text-white" />
        </div>
        <h1 className="text-4xl font-900 tracking-tight text-muted-white">
          Welcome to <span className="bg-gradient-to-r from-brand-light to-accent-teal bg-clip-text text-transparent">EmoTune</span>
        </h1>
        <p className="mt-3 text-base text-muted">
          AI-powered music that adapts to your emotions in real time
        </p>
      </div>

      {/* Login card */}
      <div className="w-full max-w-sm animate-fade-in">
        <div className="card p-8">
          <div className="section-title mb-5">Get Started</div>
          <input
            className="input mb-4"
            placeholder="Enter your name…"
            value={name}
            onChange={e => setName(e.target.value)}
            onKeyDown={e => e.key === "Enter" && handleLogin()}
          />
          {error && <p className="mb-3 text-xs text-accent-red">{error}</p>}
          <button className="btn-primary w-full" onClick={handleLogin} disabled={loading}>
            {loading ? (
              <span className="flex items-center gap-2">
                <span className="h-4 w-4 rounded-full border-2 border-white/30 border-t-white animate-spin" />
                Connecting…
              </span>
            ) : "Login / Create Account"}
          </button>
        </div>
      </div>

      {/* Feature grid */}
      <div className="mt-12 grid w-full max-w-2xl grid-cols-3 gap-4 animate-fade-in">
        {[
          { icon: Brain,    title: "EmoNet Detection",           desc: "Real-time valence & arousal from webcam" },
          { icon: Sparkles, title: "SAC Reinforcement Learning", desc: "Global agent personalised via your profile" },
          { icon: Target,   title: "Emotion Targeting",          desc: "Music steers you to your desired mood" },
        ].map(({ icon: Icon, title, desc }) => (
          <div key={title} className="card p-5 text-center hover:border-brand/40 transition-colors">
            <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-brand/15">
              <Icon className="h-5 w-5 text-brand" />
            </div>
            <div className="mb-1 text-sm font-600 text-muted-white">{title}</div>
            <div className="text-xs text-muted">{desc}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
