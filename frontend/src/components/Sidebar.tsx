import { Music, Zap, BarChart2, FlaskConical, Camera, LogIn } from "lucide-react";
import { Page } from "../App";
import { LoginResponse } from "../api";

interface Props {
  page: Page;
  setPage: (p: Page) => void;
  user: LoginResponse;
}

const NAV = [
  { id: "emotion",         icon: Camera,       label: "Capture Emotion" },
  { id: "recommendations", icon: Music,         label: "Recommendations" },
  { id: "dashboard",       icon: BarChart2,     label: "User Dashboard" },
  { id: "evaluation",      icon: FlaskConical,  label: "RL Evaluation" },
] as const;

export default function Sidebar({ page, setPage, user }: Props) {
  return (
    <aside className="relative z-20 flex h-screen w-60 flex-shrink-0 flex-col border-r border-bg-border bg-bg-surface/80 backdrop-blur-xl">
      {/* Logo */}
      <div className="flex flex-col items-center py-7 px-4">
        <div className="mb-2 flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-brand to-brand-light shadow-brand">
          <Music className="h-6 w-6 text-white" />
        </div>
        <div className="text-base font-800 tracking-tight text-muted-white">EmoTune</div>
        <div className="mt-0.5 text-[0.6rem] font-600 uppercase tracking-[0.16em] text-brand">
          AI Music Recommender
        </div>
      </div>

      <div className="mx-4 border-t border-bg-border" />

      {/* User chip */}
      <div className="mx-3 mt-4 rounded-xl border border-bg-border bg-brand/5 p-3">
        <div className="section-title mb-1.5">Session</div>
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-full bg-brand/20 text-xs font-700 text-brand">
            {user.name[0].toUpperCase()}
          </div>
          <div className="text-sm font-600 text-muted-white truncate">{user.name}</div>
        </div>
        <div className="mt-2 text-[0.65rem] text-muted-dim">
          Global SAC · Per-user buffer
        </div>
      </div>

      {/* Nav */}
      <nav className="mt-4 flex flex-col gap-1 px-3">
        {NAV.map(({ id, icon: Icon, label }) => (
          <button
            key={id}
            onClick={() => setPage(id)}
            className={`nav-item ${page === id ? "nav-item-active" : ""}`}
          >
            <Icon className="h-4 w-4 flex-shrink-0" />
            <span>{label}</span>
          </button>
        ))}
      </nav>

      <div className="flex-1" />

      {/* Footer */}
      <div className="px-4 pb-6 text-[0.6rem] leading-relaxed text-muted-dim text-center">
        EmoNet + Soft Actor-Critic<br />
        Valence-Arousal Emotion Space<br />
        18-dim enriched state
      </div>
    </aside>
  );
}
