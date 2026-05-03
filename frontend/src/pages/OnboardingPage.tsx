import { useEffect, useState } from "react";
import { CheckCircle, ChevronRight, Loader2 } from "lucide-react";
import api, { LoginResponse } from "../api";

interface Props { user: LoginResponse; onDone: () => void; }

const LANGUAGES = ["English","Hindi","Tamil","Spanish","Korean","French","Portuguese","Other"];
const STEPS = ["Genres", "Artists", "Language", "Confirm"] as const;

export default function OnboardingPage({ user, onDone }: Props) {
  const [step,     setStep]    = useState(0);
  const [genres,   setGenres]  = useState<string[]>([]);
  const [artists,  setArtists] = useState<string[]>([]);
  const [language, setLang]    = useState("English");
  const [options,  setOptions] = useState<{ genres: string[]; artists: string[] }>({ genres: [], artists: [] });
  const [saving,   setSaving]  = useState(false);

  useEffect(() => {
    api.get("/api/onboarding/options").then(r => setOptions(r.data));
  }, []);

  const toggle = <T extends string>(arr: T[], val: T, max: number): T[] =>
    arr.includes(val) ? arr.filter(x => x !== val) : arr.length < max ? [...arr, val] : arr;

  const canNext = [
    genres.length >= 1,
    true,
    true,
    true,
  ][step];

  const handleFinish = async () => {
    setSaving(true);
    await api.post("/api/onboarding", {
      user_id: user.user_id, genres, artists, language,
    });
    setSaving(false);
    onDone();
  };

  return (
    <div className="flex min-h-screen flex-col items-center justify-center px-6 py-12">
      <div className="w-full max-w-2xl animate-slide-up">

        {/* Header */}
        <div className="mb-8 text-center">
          <h1 className="text-3xl font-800 text-muted-white">Set Up Your Profile</h1>
          <p className="mt-2 text-sm text-muted">
            This helps us personalise your SAC agent from the very first recommendation
          </p>
        </div>

        {/* Step indicator */}
        <div className="mb-8 flex items-center justify-center gap-2">
          {STEPS.map((s, i) => (
            <div key={s} className="flex items-center gap-2">
              <div className={`flex h-7 w-7 items-center justify-center rounded-full text-xs font-700 transition-all
                ${i < step ? "bg-accent-green text-white" : i === step ? "bg-brand text-white shadow-brand" : "bg-bg-border text-muted-dim"}`}>
                {i < step ? <CheckCircle className="h-4 w-4" /> : i + 1}
              </div>
              <span className={`text-xs ${i === step ? "text-muted-white font-600" : "text-muted-dim"}`}>{s}</span>
              {i < STEPS.length - 1 && <div className="h-px w-8 bg-bg-border" />}
            </div>
          ))}
        </div>

        <div className="card p-8">
          {/* Step 0 — Genres */}
          {step === 0 && (
            <div>
              <div className="section-title mb-2">Favourite Genres</div>
              <p className="mb-5 text-xs text-muted">Pick 1–5 genres you enjoy the most</p>
              <div className="flex flex-wrap gap-2">
                {options.genres.slice(0, 30).map(g => (
                  <button key={g} onClick={() => setGenres(p => toggle(p, g, 5))}
                    className={`rounded-full px-3 py-1 text-xs font-500 border transition-all
                      ${genres.includes(g)
                        ? "border-brand bg-brand/20 text-brand-light"
                        : "border-bg-border text-muted hover:border-brand/40"}`}>
                    {g}
                  </button>
                ))}
              </div>
              {genres.length > 0 && (
                <p className="mt-4 text-xs text-accent-green">✓ {genres.join(", ")}</p>
              )}
            </div>
          )}

          {/* Step 1 — Artists */}
          {step === 1 && (
            <div>
              <div className="section-title mb-2">Favourite Artists</div>
              <p className="mb-5 text-xs text-muted">Pick up to 3 artists (optional but recommended)</p>
              <div className="flex flex-wrap gap-2 max-h-64 overflow-y-auto pr-1">
                {options.artists.slice(0, 60).map(a => (
                  <button key={a} onClick={() => setArtists(p => toggle(p, a, 3))}
                    className={`rounded-full px-3 py-1 text-xs font-500 border transition-all
                      ${artists.includes(a)
                        ? "border-brand bg-brand/20 text-brand-light"
                        : "border-bg-border text-muted hover:border-brand/40"}`}>
                    {a}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Step 2 — Language */}
          {step === 2 && (
            <div>
              <div className="section-title mb-2">Language Preference</div>
              <p className="mb-5 text-xs text-muted">We'll prioritise songs in your preferred language</p>
              <div className="grid grid-cols-4 gap-3">
                {LANGUAGES.map(l => (
                  <button key={l} onClick={() => setLang(l)}
                    className={`rounded-xl border py-3 text-sm font-500 transition-all
                      ${language === l
                        ? "border-brand bg-brand/15 text-brand-light shadow-brand"
                        : "border-bg-border text-muted hover:border-brand/30"}`}>
                    {l}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Step 3 — Confirm */}
          {step === 3 && (
            <div className="space-y-4">
              <div className="section-title mb-4">Confirm Your Profile</div>
              {[
                ["Genres",    genres.join(", ") || "—"],
                ["Artists",   artists.join(", ") || "Any"],
                ["Language",  language],
              ].map(([k, v]) => (
                <div key={k} className="flex justify-between rounded-xl border border-bg-border bg-bg-surface p-3 text-sm">
                  <span className="text-muted">{k}</span>
                  <span className="font-600 text-muted-white">{v}</span>
                </div>
              ))}
              <div className="mt-4 rounded-xl border border-accent-teal/30 bg-accent-teal/5 p-4 text-xs text-muted-bright">
                💡 Your audio preference vector will be computed from matching songs in the dataset.
                The SAC agent will use this profile for personalized recommendations from session 1.
              </div>
            </div>
          )}

          {/* Navigation */}
          <div className="mt-8 flex justify-between">
            <button className="btn-ghost" onClick={() => setStep(s => s - 1)} disabled={step === 0}>
              Back
            </button>
            {step < 3 ? (
              <button className="btn-primary" onClick={() => setStep(s => s + 1)} disabled={!canNext}>
                Next <ChevronRight className="h-4 w-4" />
              </button>
            ) : (
              <button className="btn-primary" onClick={handleFinish} disabled={saving}>
                {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : "Start EmoTune ✨"}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
