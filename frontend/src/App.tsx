import { useState } from "react";
import { LoginResponse } from "./api";
import Sidebar from "./components/Sidebar";
import LoginPage from "./pages/LoginPage";
import OnboardingPage from "./pages/OnboardingPage";
import EmotionPage from "./pages/EmotionPage";
import RecommendationsPage from "./pages/RecommendationsPage";
import DashboardPage from "./pages/DashboardPage";
import EvaluationPage from "./pages/EvaluationPage";

export type Page = "login" | "onboarding" | "emotion" | "recommendations" | "dashboard" | "evaluation";

export default function App() {
  const [page, setPage]   = useState<Page>("login");
  const [user,  setUser]  = useState<LoginResponse | null>(null);

  const handleLogin = (u: LoginResponse) => {
    setUser(u);
    setPage(u.onboarding_complete ? "emotion" : "onboarding");
  };

  const handleOnboardingDone = () => setPage("emotion");

  return (
    <div className="flex h-screen overflow-hidden">
      {/* Background gradient */}
      <div className="pointer-events-none fixed inset-0 z-0"
           style={{background:"radial-gradient(ellipse at 20% 10%, rgba(108,99,255,0.08) 0%, transparent 60%), radial-gradient(ellipse at 80% 80%, rgba(26,188,156,0.05) 0%, transparent 60%), #0a0a14"}} />

      {user && (
        <Sidebar
          page={page}
          setPage={setPage}
          user={user}
        />
      )}

      <main className={`relative z-10 flex-1 overflow-y-auto ${user ? "ml-0" : ""}`}>
        {page === "login" && (
          <LoginPage onLogin={handleLogin} />
        )}
        {page === "onboarding" && user && (
          <OnboardingPage user={user} onDone={handleOnboardingDone} />
        )}
        {page === "emotion" && user && (
          <EmotionPage user={user} onSessionStarted={() => setPage("recommendations")} />
        )}
        {page === "recommendations" && user && (
          <RecommendationsPage user={user} onDone={() => setPage("dashboard")} />
        )}
        {page === "dashboard" && user && (
          <DashboardPage user={user} />
        )}
        {page === "evaluation" && user && (
          <EvaluationPage user={user} />
        )}
      </main>
    </div>
  );
}
