import { useState } from "react";
import { Camera, Loader2, PlayCircle } from "lucide-react";
import api, { LoginResponse } from "../api";

interface Props { user: LoginResponse; onSessionStarted: () => void; }

const EMOTIONS = ["happy","calm","relaxed","focused","neutral","energetic"] as const;

const EMOTION_META: Record<string, { color: string; desc: string }> = {
  happy:     { color: "#f39c12", desc: "Positive, joyful, bright"  },
  calm:      { color: "#1abc9c", desc: "Peaceful, serene"           },
  relaxed:   { color: "#2d9cdb", desc: "At ease, laid-back"         },
  focused:   { color: "#9b59b6", desc: "Alert, concentrated"        },
  neutral:   { color: "#8888aa", desc: "Balanced, resting"          },
  energetic: { color: "#e74c3c", desc: "High energy, driven"        },
};

export default function EmotionPage({ user, onSessionStarted }: Props) {
  const [target,     setTarget]     = useState<string>("happy");
  const [capturing,  setCapturing]  = useState(false);
  const [starting,   setStarting]   = useState(false);
  const [emotion,    setEmotion]    = useState<{ valence: number; arousal: number; expression: string } | null>(null);
  const [error,      setError]      = useState("");

  const captureEmotion = async () => {
    setCapturing(true); setError("");
    try {
      const res = await api.post("/api/capture-emotion");
      setEmotion(res.data);
    } catch (e: unknown) {
      const msg = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail || "Capture failed";
      setError(msg);
    } finally {
      setCapturing(false);
    }
  };

  const startSession = async () => {
    if (!emotion) return;
    setStarting(true);
    try {
      await api.post("/api/session/start", {
        user_id:        user.user_id,
        target_emotion: target,
        current_v:      emotion.valence,
        current_a:      emotion.arousal,
        expression:     emotion.expression,
      });
      onSessionStarted();
    } catch {
      setError("Could not start session");
    } finally {
      setStarting(false);
    }
  };

  return (
    <div className="p-8 max-w-4xl mx-auto animate-fade-in">
      <h1 className="text-3xl font-800 text-muted-white mb-1">🎭 Capture Your Emotion</h1>
      <p className="text-sm text-muted mb-8">Point your webcam and let EmoNet read your current mood</p>

      <div className="grid grid-cols-2 gap-6">
        {/* Left — Target + Capture */}
        <div className="space-y-5">
          {/* Target selector */}
          <div className="card p-5">
            <div className="section-title mb-3">🎯 Target Emotional State</div>
            <div className="grid grid-cols-3 gap-2">
              {EMOTIONS.map(e => {
                const meta = EMOTION_META[e];
                const selected = target === e;
                return (
                  <button key={e} onClick={() => setTarget(e)}
                    className={`rounded-xl border p-3 text-center transition-all duration-200
                      ${selected
                        ? "border-transparent shadow-brand"
                        : "border-bg-border hover:border-brand/30 bg-bg-surface"}`}
                    style={selected ? { background: `${meta.color}22`, borderColor: meta.color } : {}}>
                    <div className="text-sm font-600 text-muted-white capitalize">{e}</div>
                    <div className="mt-0.5 text-[0.6rem] text-muted">{meta.desc}</div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Capture button */}
          <button className="btn-primary w-full py-4 text-base" onClick={captureEmotion} disabled={capturing}>
            {capturing
              ? <><Loader2 className="h-5 w-5 animate-spin" /> Analysing via EmoNet…</>
              : <><Camera className="h-5 w-5" /> Capture Current Emotion</>}
          </button>

          {error && <p className="text-xs text-accent-red">{error}</p>}

          {/* Current emotion result */}
          {emotion && (
            <div className="card p-5 border-accent-teal/30 animate-fade-in">
              <div className="section-title mb-3">Detected Emotion</div>
              <div className="text-2xl font-800 text-muted-white capitalize mb-1">{emotion.expression}</div>
              <div className="flex gap-4 text-sm text-muted mb-4">
                <span>Valence: <b className="text-muted-white">{emotion.valence.toFixed(3)}</b></span>
                <span>Arousal: <b className="text-muted-white">{emotion.arousal.toFixed(3)}</b></span>
              </div>
              <button className="btn-primary w-full" onClick={startSession} disabled={starting}>
                {starting
                  ? <><Loader2 className="h-4 w-4 animate-spin" /> Starting session…</>
                  : <><PlayCircle className="h-4 w-4" /> Start Session → {target}</>}
              </button>
            </div>
          )}
        </div>

        {/* Right — VA diagram */}
        <div className="card p-5 flex flex-col items-center justify-center">
          <div className="section-title mb-4 text-center">Valence-Arousal Space</div>
          <VADiagram
            currentV={emotion?.valence ?? null}
            currentA={emotion?.arousal ?? null}
            targetEmotion={target}
          />
          <div className="mt-3 flex gap-4 text-[0.65rem] text-muted-dim">
            <span>● current</span>
            <span>⊙ target</span>
          </div>
        </div>
      </div>
    </div>
  );
}

// ── Inline SVG VA diagram ────────────────────────────────────────
const TARGET_VA: Record<string, [number, number]> = {
  happy:     [0.60,  0.30],
  calm:      [0.50, -0.40],
  relaxed:   [0.45, -0.50],
  focused:   [0.35,  0.20],
  neutral:   [0.00,  0.00],
  energetic: [0.65,  0.70],
};

const ZONES = [
  [-0.67,  0.67, "TENSE"],    [0,  0.67, "ALERT"],    [0.67,  0.67, "EXCITED"],
  [-0.67,  0,    "SAD"],      [0,  0,    "NEUTRAL"],  [0.67,  0,    "HAPPY"],
  [-0.67, -0.67, "DEPRESSED"],[0, -0.67, "CALM"],     [0.67, -0.67, "CONTENT"],
];

function VADiagram({ currentV, currentA, targetEmotion }: {
  currentV: number | null; currentA: number | null; targetEmotion: string;
}) {
  const size = 260;
  const pad  = 20;
  const inner = size - pad * 2;

  // Map [-1,1] → SVG coordinates
  const toSVG = (v: number, a: number) => [
    pad + ((v + 1) / 2) * inner,
    pad + ((1 - a) / 2) * inner,   // flip Y
  ];

  const [tv, ta] = TARGET_VA[targetEmotion] ?? [0, 0];
  const [tsx, tsy] = toSVG(tv, ta);
  const [cx,  cy ] = currentV != null ? toSVG(currentV, currentA!) : [null, null];

  return (
    <svg width={size} height={size} style={{ background: "#12121f", borderRadius: 14 }}>
      {/* Grid lines */}
      {[-1/3, 1/3].map(v => {
        const [x] = toSVG(v, 0);
        return <line key={v} x1={x} y1={pad} x2={x} y2={size - pad} stroke="#2a2a44" strokeWidth={0.8} strokeDasharray="4 3" />;
      })}
      {[-1/3, 1/3].map(a => {
        const [, y] = toSVG(0, a);
        return <line key={a} x1={pad} y1={y} x2={size - pad} y2={y} stroke="#2a2a44" strokeWidth={0.8} strokeDasharray="4 3" />;
      })}
      {/* Axes */}
      <line x1={pad} y1={size/2} x2={size - pad} y2={size/2} stroke="#33334a" strokeWidth={0.5} />
      <line x1={size/2} y1={pad} x2={size/2} y2={size - pad} stroke="#33334a" strokeWidth={0.5} />

      {/* Zone labels */}
      {ZONES.map(([v, a, lbl]) => {
        const [x, y] = toSVG(v as number, a as number);
        return <text key={lbl as string} x={x} y={y} textAnchor="middle" dominantBaseline="middle"
          fill="#444466" fontSize={7} fontWeight={600}>{lbl as string}</text>;
      })}

      {/* Target circle */}
      <circle cx={tsx} cy={tsy} r={10} fill="none" stroke="#ccccee" strokeWidth={1.5} />
      <circle cx={tsx} cy={tsy} r={4}  fill="#ccccee" />

      {/* Current position */}
      {cx != null && <circle cx={cx} cy={cy!} r={8} fill="#6c63ff" stroke="#0a0a14" strokeWidth={2}
        style={{ filter: "drop-shadow(0 0 6px rgba(108,99,255,0.7))" }} />}
    </svg>
  );
}
