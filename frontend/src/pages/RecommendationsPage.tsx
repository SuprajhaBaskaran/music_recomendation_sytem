import { useEffect, useState, useCallback, useRef } from "react";
import { Loader2, Zap, CheckCircle2, Star, Play, Pause, SkipForward, Volume2, Navigation } from "lucide-react";
import api, { LoginResponse, Song, SessionStatus } from "../api";

interface Props { user: LoginResponse; onDone: () => void; }

interface TrackState {
  previewUrl: string | null;
  loadingPreview: boolean;
  // listen tracking
  listenSeconds: number;
  status: "Played fully" | "Played partially" | "Skipped early";
  started: boolean;
  // rating
  rating: number;
}

// ── iTunes 30-sec preview lookup (multi-strategy) ───────────────
async function fetchPreview(track: string, artist: string): Promise<string | null> {
  // Try progressively looser queries until we get a hit
  const queries = [
    `${track} ${artist}`,          // exact: title + artist
    track,                          // title only
    `${artist} ${track.split("(")[0].trim()}`, // artist + clean title (strip remix/feat)
  ];
  for (const q of queries) {
    try {
      const res  = await fetch(
        `https://itunes.apple.com/search?term=${encodeURIComponent(q)}&entity=song&limit=5&media=music`
      );
      const data = await res.json();
      const hit  = data.results?.find((r: { previewUrl?: string }) => r.previewUrl);
      if (hit?.previewUrl) return hit.previewUrl;
    } catch { /* ignore network errors, try next query */ }
  }
  return null;
}

// ── Listen duration → status ─────────────────────────────────────
function listenStatus(secs: number, duration: number): "Played fully" | "Played partially" | "Skipped early" {
  if (duration > 0 && secs >= duration * 0.85) return "Played fully";
  if (secs >= 20)  return "Played fully";
  if (secs >= 8)   return "Played partially";
  return "Skipped early";
}

// ── Star rating component ─────────────────────────────────────────
function StarRating({ value, onChange }: { value: number; onChange: (v: number) => void }) {
  const [hovered, setHovered] = useState(0);
  return (
    <div className="flex gap-1">
      {[1, 2, 3, 4, 5].map(s => (
        <button
          key={s}
          onClick={() => onChange(s)}
          onMouseEnter={() => setHovered(s)}
          onMouseLeave={() => setHovered(0)}
          className="transition-transform hover:scale-125 active:scale-110"
          title={["", "Terrible", "Bad", "Okay", "Good", "Loved it!"][s]}
        >
          <Star
            className="h-5 w-5 transition-colors"
            fill={(hovered || value) >= s ? "#f39c12" : "none"}
            stroke={(hovered || value) >= s ? "#f39c12" : "#555577"}
          />
        </button>
      ))}
      <span className="ml-1.5 text-xs text-muted-dim self-center">
        {value > 0 ? ["", "Terrible", "Bad", "Okay", "Good", "Loved it!"][value] : "Rate"}
      </span>
    </div>
  );
}

// ── Mini audio player ─────────────────────────────────────────────
function MiniPlayer({
  url, trackName, onProgress, onEnded,
}: {
  url: string;
  trackName: string;
  onProgress: (secs: number, duration: number) => void;
  onEnded: (secs: number, duration: number) => void;
}) {
  const audioRef  = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying]   = useState(false);
  const [current, setCurrent]   = useState(0);
  const [duration, setDuration] = useState(0);

  const toggle = () => {
    const a = audioRef.current;
    if (!a) return;
    if (playing) { a.pause(); } else { a.play(); }
    setPlaying(p => !p);
  };

  return (
    <div className="mt-3 rounded-xl border border-bg-border bg-bg-surface px-4 py-3">
      <audio
        ref={audioRef}
        src={url}
        onTimeUpdate={e => {
          const t = (e.target as HTMLAudioElement).currentTime;
          const d = (e.target as HTMLAudioElement).duration || 0;
          setCurrent(t);
          setDuration(d);
          onProgress(t, d);
        }}
        onEnded={e => {
          const t = (e.target as HTMLAudioElement).currentTime;
          const d = (e.target as HTMLAudioElement).duration || 0;
          setPlaying(false);
          onEnded(t, d);
        }}
        onLoadedMetadata={e => {
          setDuration((e.target as HTMLAudioElement).duration);
        }}
      />

      <div className="flex items-center gap-3">
        <button
          onClick={toggle}
          className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-full
                     bg-gradient-to-br from-brand to-brand-light shadow-brand
                     transition-transform hover:scale-110 active:scale-95"
        >
          {playing
            ? <Pause className="h-4 w-4 text-white" />
            : <Play  className="h-4 w-4 text-white ml-0.5" />}
        </button>

        <div className="flex-1">
          <div className="flex justify-between text-[0.65rem] text-muted-dim mb-1">
            <span className="truncate max-w-[140px]">{trackName}</span>
            <span>{Math.floor(current)}s / {Math.floor(duration)}s</span>
          </div>
          {/* Progress bar */}
          <div className="h-1.5 rounded-full bg-bg-border overflow-hidden">
            <div
              className="h-full rounded-full bg-gradient-to-r from-brand to-accent-teal transition-all"
              style={{ width: duration > 0 ? `${(current / duration) * 100}%` : "0%" }}
            />
          </div>
        </div>

        <Volume2 className="h-4 w-4 text-muted-dim flex-shrink-0" />
      </div>

      <p className="mt-1.5 text-[0.6rem] text-muted-dim text-right">
        30-sec preview via iTunes
      </p>
    </div>
  );
}

// ── Valence-Arousal Plane ─────────────────────────────────────────
const ZONE_LABELS = [
  [-0.67,  0.67, "TENSE"],   [0,  0.67, "ALERT"],   [0.67,  0.67, "EXCITED"],
  [-0.67,  0.0,  "SAD"],     [0,  0.0,  "NEUTRAL"], [0.67,  0.0,  "HAPPY"],
  [-0.67, -0.67, "DEPRESSED"],[0,-0.67, "CALM"],    [0.67, -0.67, "CONTENT"],
];

function VAPanel({
  history, targetV, targetA, targetEmotion, distance, initialDist,
}: {
  history: [number, number][];
  targetV: number;
  targetA: number;
  targetEmotion: string;
  distance: number;
  initialDist: number;
}) {
  const SIZE = 260;
  const PAD  = 22;
  const INNER = SIZE - PAD * 2;

  const toSVG = (v: number, a: number): [number, number] => [
    PAD + ((v + 1) / 2) * INNER,
    PAD + ((1 - a) / 2) * INNER,
  ];

  const [tx, ty] = toSVG(targetV, targetA);
  const last = history[history.length - 1];
  const [cx, cy] = last ? toSVG(last[0], last[1]) : [null, null];

  // Build trajectory path
  const pathD = history.length > 1
    ? history.map(([v, a], i) => {
        const [x, y] = toSVG(v, a);
        return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(" ")
    : "";

  const progressPct = Math.round(Math.max(0, Math.min(100, (1 - distance / Math.max(initialDist, 0.001)) * 100)));

  return (
    <div className="card p-4 sticky top-6">
      <div className="section-title mb-1 flex items-center gap-2">
        <Navigation className="h-3.5 w-3.5" />
        Valence-Arousal Plane
      </div>
      <p className="text-[0.65rem] text-muted-dim mb-3">
        Watch your emotion move toward{" "}
        <span className="capitalize text-brand font-600">{targetEmotion}</span>
      </p>

      {/* SVG diagram */}
      <svg width={SIZE} height={SIZE}
        style={{ background: "#0d0d1a", borderRadius: 12, display: "block", margin: "0 auto" }}>

        {/* Dashed zone grid lines */}
        {[-1/3, 1/3].map(v => {
          const [x] = toSVG(v, 0);
          return <line key={`v${v}`} x1={x} y1={PAD} x2={x} y2={SIZE - PAD}
            stroke="#2a2a44" strokeWidth={0.8} strokeDasharray="4 3" />;
        })}
        {[-1/3, 1/3].map(a => {
          const [, y] = toSVG(0, a);
          return <line key={`a${a}`} x1={PAD} y1={y} x2={SIZE - PAD} y2={y}
            stroke="#2a2a44" strokeWidth={0.8} strokeDasharray="4 3" />;
        })}

        {/* Axis centre lines */}
        <line x1={PAD} y1={SIZE / 2} x2={SIZE - PAD} y2={SIZE / 2}
          stroke="#33334a" strokeWidth={0.4} />
        <line x1={SIZE / 2} y1={PAD} x2={SIZE / 2} y2={SIZE - PAD}
          stroke="#33334a" strokeWidth={0.4} />

        {/* Zone labels */}
        {ZONE_LABELS.map(([v, a, lbl]) => {
          const [x, y] = toSVG(v as number, a as number);
          return <text key={lbl as string} x={x} y={y}
            textAnchor="middle" dominantBaseline="middle"
            fill="#33334a" fontSize={7} fontWeight={700}>
            {lbl as string}
          </text>;
        })}

        {/* Trajectory path with gradient-like dashes */}
        {pathD && (
          <path d={pathD} fill="none" stroke="#6c63ff" strokeWidth={1.8}
            opacity={0.55} strokeDasharray="4 2" />
        )}

        {/* Past position dots (fade older ones) */}
        {history.slice(0, -1).map(([v, a], i) => {
          const [x, y] = toSVG(v, a);
          const opacity = 0.15 + (i / Math.max(history.length - 1, 1)) * 0.4;
          return <circle key={i} cx={x} cy={y} r={3.5}
            fill="#6c63ff" opacity={opacity} />;
        })}

        {/* Target star ☆ */}
        <text x={tx} y={ty} textAnchor="middle" dominantBaseline="middle"
          fontSize={16} style={{ userSelect: "none" }}>⭐</text>

        {/* Target ring */}
        <circle cx={tx} cy={ty} r={14}
          fill="none" stroke="rgba(255,255,255,0.18)" strokeWidth={1}
          strokeDasharray="3 3" />

        {/* Current position — glowing dot */}
        {cx !== null && (
          <>
            {/* Outer glow ring */}
            <circle cx={cx} cy={cy!} r={14}
              fill="rgba(108,99,255,0.12)" stroke="rgba(108,99,255,0.3)" strokeWidth={1} />
            {/* Main dot */}
            <circle cx={cx} cy={cy!} r={8}
              fill="#6c63ff" stroke="#0a0a14" strokeWidth={2}
              style={{ filter: "drop-shadow(0 0 6px rgba(108,99,255,0.9))" }} />
            {/* Arrow line to target */}
            <line
              x1={cx} y1={cy!}
              x2={tx + (tx - cx) * 0.15}
              y2={ty + (ty - cy!) * 0.15}
              stroke="rgba(108,99,255,0.4)" strokeWidth={1}
              markerEnd="url(#arrow)"
              strokeDasharray="3 3"
            />
          </>
        )}

        {/* Arrow marker def */}
        <defs>
          <marker id="arrow" markerWidth={6} markerHeight={6}
            refX={3} refY={3} orient="auto">
            <path d="M0,0 L0,6 L6,3 z" fill="rgba(108,99,255,0.5)" />
          </marker>
        </defs>

        {/* Axis labels */}
        <text x={SIZE / 2} y={SIZE - 4} textAnchor="middle" fill="#444466" fontSize={7}>
          ← Negative · Valence · Positive →
        </text>
        <text x={6} y={SIZE / 2} textAnchor="middle" fill="#444466" fontSize={7}
          transform={`rotate(-90,6,${SIZE / 2})`}>
          ← Low · Arousal · High →
        </text>
      </svg>

      {/* Legend */}
      <div className="mt-3 flex justify-center gap-4 text-[0.6rem] text-muted-dim">
        <span><span className="inline-block w-2.5 h-2.5 rounded-full bg-brand mr-1 align-middle" />you</span>
        <span>⭐ target</span>
        <span><span className="inline-block w-4 h-px bg-brand/50 mr-1 align-middle" style={{display:'inline-block'}} />path</span>
      </div>

      {/* Distance progress */}
      <div className="mt-4">
        <div className="flex justify-between text-[0.65rem] text-muted-dim mb-1">
          <span>Closing distance</span>
          <span className="text-brand font-700">{progressPct}%</span>
        </div>
        <div className="h-1.5 rounded-full bg-bg-border overflow-hidden">
          <div
            className="h-full rounded-full bg-gradient-to-r from-brand to-accent-teal transition-all duration-700"
            style={{ width: `${progressPct}%` }}
          />
        </div>
        <div className="mt-1.5 flex justify-between text-[0.6rem] text-muted-dim">
          <span>dist: {distance.toFixed(3)}</span>
          <span>{history.length} rounds</span>
        </div>
      </div>

      {/* Round history pills */}
      {history.length > 1 && (
        <div className="mt-3">
          <div className="section-title mb-2">Round History</div>
          <div className="space-y-1">
            {history.map(([v, a], i) => (
              <div key={i} className="flex items-center gap-2 text-[0.65rem]">
                <div className="flex h-4 w-4 items-center justify-center rounded-full text-[0.5rem] font-700"
                  style={{
                    background: i === history.length - 1 ? "#6c63ff" : `rgba(108,99,255,${0.15 + i * 0.1})`,
                    color: i === history.length - 1 ? "white" : "#8888aa",
                  }}>
                  {i + 1}
                </div>
                <span className="text-muted-dim">
                  V:{v.toFixed(2)} A:{a.toFixed(2)}
                </span>
                {i === history.length - 1 && (
                  <span className="text-brand text-[0.55rem]">← now</span>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// ── Main page ─────────────────────────────────────────────────────
export default function RecommendationsPage({ user, onDone }: Props) {
  const [status,     setStatus]     = useState<SessionStatus | null>(null);
  const [songs,      setSongs]      = useState<Song[]>([]);
  const [method,     setMethod]     = useState<"cold" | "profile" | "sac">("cold");
  const [tracks,     setTracks]     = useState<Record<string, TrackState>>({});
  const [loading,    setLoading]    = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [roundKey,   setRoundKey]   = useState(0);

  const fetchStatus = useCallback(async () => {
    const res = await api.get<SessionStatus>(`/api/session/${user.user_id}/status`);
    setStatus(res.data);
    return res.data;
  }, [user.user_id]);

  const fetchRecs = useCallback(async () => {
    setLoading(true);
    try {
      const s = await fetchStatus();
      if (s.reached_target) { onDone(); return; }

      const res  = await api.get(`/api/recommendations/${user.user_id}`);
      const list: Song[] = res.data.songs;
      setSongs(list);
      setMethod(res.data.method);

      // Initialise track state + fetch iTunes previews in parallel
      const init: Record<string, TrackState> = {};
      list.forEach(song => {
        init[song.track_name] = {
          previewUrl: null, loadingPreview: true,
          listenSeconds: 0, status: "Skipped early",
          started: false, rating: 0,
        };
      });
      setTracks(init);

      // Fetch previews concurrently; auto-mark no-preview songs so user isn't blocked
      list.forEach(async song => {
        const url = await fetchPreview(song.track_name, song.artist_name);
        setTracks(prev => ({
          ...prev,
          [song.track_name]: {
            ...prev[song.track_name],
            previewUrl:     url,
            loadingPreview: false,
            // If no preview found → auto-mark as started+skipped so user can still rate & submit
            ...(url === null ? { started: true, status: "Skipped early" as const } : {}),
          },
        }));
      });
    } finally {
      setLoading(false);
    }
  }, [user.user_id, fetchStatus, onDone]);

  useEffect(() => { fetchRecs(); }, [roundKey]);

  const handleProgress = (name: string, secs: number, dur: number) => {
    setTracks(prev => ({
      ...prev,
      [name]: {
        ...prev[name],
        listenSeconds: secs,
        started: true,
        status: listenStatus(secs, dur),
      },
    }));
  };

  const handleSkip = (name: string) => {
    setTracks(prev => ({
      ...prev,
      [name]: { ...prev[name], status: "Skipped early", rating: prev[name].rating || 1 },
    }));
  };

  const handleRate = (name: string, val: number) => {
    setTracks(prev => ({ ...prev, [name]: { ...prev[name], rating: val } }));
  };

  const canSubmit = songs.every(s => {
    const t = tracks[s.track_name];
    return t?.started && t?.rating > 0;
  });

  const submitFeedback = async () => {
    if (!canSubmit) return;
    setSubmitting(true);
    try {
      let cap = { data: { valence: 0, arousal: 0, expression: "neutral" } };
      try { cap = await api.post("/api/capture-emotion"); } catch { /* webcam optional */ }

      const feedback = songs.map(s => ({
        track_name: s.track_name,
        status:     tracks[s.track_name]?.status  ?? "Skipped early",
        rating:     tracks[s.track_name]?.rating  ?? 3,
      }));

      const res = await api.post("/api/feedback", {
        user_id:    user.user_id,
        feedback,
        new_v:      cap.data.valence,
        new_a:      cap.data.arousal,
        expression: cap.data.expression,
      });
      if (res.data.reached_target) { onDone(); return; }
      setRoundKey(k => k + 1);
    } finally {
      setSubmitting(false);
    }
  };

  const METHOD_BADGE: Record<string, string> = {
    cold: "badge-cold", profile: "badge-profile", sac: "badge-sac",
  };
  const METHOD_LABEL: Record<string, string> = {
    cold: "Cold Start", profile: "Profile", sac: "SAC",
  };
  const STATUS_COLOR: Record<string, string> = {
    "Played fully":    "text-accent-green",
    "Played partially":"text-accent-amber",
    "Skipped early":   "text-accent-red",
  };
  const STATUS_ICON: Record<string, string> = {
    "Played fully": "✅", "Played partially": "⏩", "Skipped early": "⏭️",
  };

  if (!status) return (
    <div className="flex h-full items-center justify-center">
      <Loader2 className="h-8 w-8 animate-spin text-brand" />
    </div>
  );

  const progress = status.progress;

  return (
    <div className="p-6 max-w-7xl mx-auto animate-fade-in">
      {/* Header */}
      <div className="flex items-start justify-between mb-4">
        <div>
          <h1 className="text-3xl font-800 text-muted-white">🎵 Round {status.round_num + 1}</h1>
          <p className="text-sm text-muted mt-1">
            Target: <span className="font-600 text-brand capitalize">{status.target_emotion}</span>
            <span className="mx-2 text-bg-border">|</span>
            Buffer: <span className="font-600 text-brand">{status.buffer_size} transitions</span>
          </p>
        </div>
        <div className={`badge-${method === "sac" ? "sac" : method === "profile" ? "profile" : "cold"} self-start`}>
          {METHOD_LABEL[method]}
        </div>
      </div>

      {/* Progress bar */}
      <div className="mb-5">
        <div className="flex justify-between text-xs text-muted mb-1.5">
          <span>Journey toward <span className="capitalize text-brand">{status.target_emotion}</span></span>
          <span className="font-700 text-brand">{Math.round(progress * 100)}%</span>
        </div>
        <div className="h-2 rounded-full bg-bg-border overflow-hidden">
          <div className="h-full rounded-full bg-gradient-to-r from-brand to-accent-teal transition-all duration-700"
               style={{ width: `${progress * 100}%` }} />
        </div>
      </div>

      {/* Two-column layout: VA panel left, songs right */}
      <div className="grid grid-cols-[280px_1fr] gap-6 items-start">
        {/* LEFT — VA plane */}
        <div>
          <VAPanel
            history={status.emotion_history}
            targetV={status.target_v}
            targetA={status.target_a}
            targetEmotion={status.target_emotion}
            distance={status.distance}
            initialDist={status.initial_dist}
          />
          {/* Metric strip under VA */}
          <div className="mt-4 grid grid-cols-2 gap-2">
            {[
              ["Valence",  status.current_v.toFixed(2)],
              ["Arousal",  status.current_a.toFixed(2)],
              ["Distance", status.distance.toFixed(3)],
              ["Played",   String(status.songs_played)],
            ].map(([label, val]) => (
              <div key={label} className="metric-card py-3">
                <div className="metric-value text-lg">{val}</div>
                <div className="metric-label">{label}</div>
              </div>
            ))}
          </div>
        </div>

        {/* RIGHT — songs + submit */}
        <div>
          {/* Instructions banner */}
          <div className="mb-5 rounded-xl border border-brand/25 bg-brand/5 px-4 py-3 text-sm text-muted-bright">
            🎧 <strong>Listen to each song</strong>, then rate it with stars.
            Listening time is auto-tracked — skip anytime to mark it skipped.
            Submit when all songs are rated.
          </div>


      {/* Song cards */}
          {/* Song cards */}
          {loading ? (
            <div className="flex items-center justify-center h-48">
              <Loader2 className="h-8 w-8 animate-spin text-brand" />
            </div>
      ) : (
        <div className="space-y-4">
          {songs.map((song, i) => {
            const t       = tracks[song.track_name];
            const skipped = t?.status === "Skipped early";
            const hasRating = (t?.rating ?? 0) > 0;
            const started   = t?.started ?? false;

            return (
              <div key={song.track_name}
                className={`song-card transition-all duration-300
                  ${skipped && !started ? "opacity-60" : "opacity-100"}`}>

                {/* Song header */}
                <div className="flex items-start justify-between mb-1">
                  <div className="flex-1 min-w-0">
                    <div className="font-700 text-muted-white truncate">
                      {i + 1}. {song.track_name}
                    </div>
                    <div className="text-xs text-muted mt-0.5">{song.artist_name} · {song.genre}</div>
                  </div>
                  <div className="flex items-center gap-2 ml-3 flex-shrink-0">
                    <span className={METHOD_BADGE[song.method]}>{METHOD_LABEL[song.method]}</span>
                    <span className="text-[0.65rem] font-mono text-muted-dim">Q {song.q_value.toFixed(2)}</span>
                  </div>
                </div>

                {/* Audio features pills */}
                <div className="flex flex-wrap gap-1 mb-3">
                  <span className="pill">♫ val {song.valence.toFixed(2)}</span>
                  <span className="pill">⚡ {song.energy.toFixed(2)} nrg</span>
                  <span className="pill">💃 {song.danceability.toFixed(2)} dnc</span>
                  <span className="pill">🥁 {song.tempo.toFixed(0)} bpm</span>
                </div>

                {/* Audio player */}
                {t?.loadingPreview ? (
                  <div className="mt-3 flex items-center gap-2 text-xs text-muted-dim">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Searching iTunes preview…
                  </div>
                ) : t?.previewUrl ? (
                  <MiniPlayer
                    url={t.previewUrl}
                    trackName={song.track_name}
                    onProgress={(s, d) => handleProgress(song.track_name, s, d)}
                    onEnded={(s, d) => handleProgress(song.track_name, s, d)}
                  />
                ) : (
                  <div className="mt-3 rounded-xl border border-accent-amber/30 bg-accent-amber/5 px-4 py-3">
                    <p className="text-xs text-accent-amber font-600 mb-1">🎵 No audio preview available</p>
                    <p className="text-[0.65rem] text-muted-dim">
                      This song has been auto-marked as skipped. Please give it a rating below to continue.
                    </p>
                  </div>
                )}

                {/* Listen status + skip + rating row */}
                <div className="mt-4 flex items-center justify-between flex-wrap gap-3">

                  {/* Listen status pill */}
                  <div className="flex items-center gap-2">
                    {started ? (
                      <span className={`text-xs font-600 ${STATUS_COLOR[t.status]}`}>
                        {STATUS_ICON[t.status]} {t.status}
                        {t.listenSeconds > 0 && (
                          <span className="ml-1 text-muted-dim font-400">
                            ({Math.floor(t.listenSeconds)}s)
                          </span>
                        )}
                      </span>
                    ) : (
                      <span className="text-xs text-muted-dim italic">Hit ▶ to start listening</span>
                    )}

                    {/* Manual skip button */}
                    <button
                      onClick={() => handleSkip(song.track_name)}
                      className="flex items-center gap-1 rounded-full border border-accent-red/30
                                 bg-accent-red/5 px-2.5 py-0.5 text-xs text-accent-red
                                 hover:bg-accent-red/15 transition-colors"
                    >
                      <SkipForward className="h-3 w-3" /> Skip
                    </button>
                  </div>

                  {/* Star rating — shown always (even before playing, so user can rate skipped tracks) */}
                  <div>
                    <div className="text-[0.6rem] text-muted-dim mb-1 uppercase tracking-wider">Your Rating</div>
                    <StarRating value={t?.rating ?? 0} onChange={v => handleRate(song.track_name, v)} />
                  </div>
                </div>

                {/* Gentle reminder if not rated yet */}
                {started && !hasRating && (
                  <p className="mt-2 text-[0.65rem] text-accent-amber animate-pulse">
                    ⭐ Please rate this song before submitting
                  </p>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Submit button */}
      <div className="mt-6">
        {!canSubmit && !loading && (
          <p className="text-xs text-muted-dim text-center mb-2">
            {songs.some(s => !tracks[s.track_name]?.started)
              ? "▶️  Listen to all songs and rate them to continue"
              : "⭐  Rate all songs to continue"}
          </p>
        )}
        <button
          className="btn-primary w-full py-4 text-base"
          onClick={submitFeedback}
          disabled={submitting || loading || !canSubmit}
        >
          {submitting
            ? <><Loader2 className="h-5 w-5 animate-spin" /> Capturing emotion & training SAC…</>
            : canSubmit
            ? <><Zap className="h-5 w-5" /> Submit Feedback & Next Round</>
            : <><CheckCircle2 className="h-5 w-5 opacity-40" /> Listen & rate all songs first</>}
        </button>
      </div>

      {/* SAC status footer */}
      {status.last_update_info?.updated && (
        <div className="mt-3 text-center text-xs text-accent-green animate-fade-in">
          ✅ SAC updated · Buffer: {status.buffer_size} transitions
        </div>
      )}
        </div>{/* end right col */}
      </div>{/* end grid */}
    </div>
  );
}
