"use client";

import { useEffect, useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type ShapImpact = {
  feature: string;
  label: string;
  value: number;
  impact: number;
  direction: "increases_risk" | "decreases_risk";
};

type PredictionResult = {
  churn_probability: number;
  risk_tier: "HIGH" | "MEDIUM" | "LOW";
  prediction: string;
  shap_explanations: ShapImpact[];
};

type SavedAccount = {
  id: number;
  name: string;
  probability: number;
  risk_tier: "HIGH" | "MEDIUM" | "LOW";
  top_driver: string;
  tenure: number;
  monthlyCharges: number;
  supportTickets: number;
  loginDays: number;
  contractType: number;
  paymentDelays: number;
};

const CONTRACT_OPTIONS = [
  { value: 0, label: "Month-to-Month" },
  { value: 1, label: "1-Year" },
  { value: 2, label: "2-Year" },
];

// Turn raw ML feature keys into real business recommendations
function getActionPlaybook(shapList: ShapImpact[], tier: string) {
  const actions: { title: string; detail: string; reason: string }[] = [];
  const risky = shapList.filter((s) => s.direction === "increases_risk").slice(0, 3);

  for (const item of risky) {
    if (item.feature === "support_tickets") {
      actions.push({
        title: "Escalate to Priority Support",
        detail: "Assign a senior rep to close all open tickets within 24 hours.",
        reason: "Frequent support issues are pushing churn risk up.",
      });
    } else if (item.feature === "contract_type") {
      actions.push({
        title: "Offer Annual Plan Discount",
        detail: "Pitch a 15% discount if they upgrade from Month-to-Month to a 1-Year plan.",
        reason: "Short-term contracts make it easy to leave.",
      });
    } else if (item.feature === "payment_delays") {
      actions.push({
        title: "Enable Flexible Billing / Auto-Pay",
        detail: "Reach out with a grace period and help set up reliable auto-pay.",
        reason: "Missed payments strongly signal cancellation risk.",
      });
    } else if (item.feature === "login_days_last_30") {
      actions.push({
        title: "Run Re-engagement Onboarding",
        detail: "Send a 1-on-1 check-in with quick tips to bring daily usage back up.",
        reason: "Low recent activity indicates fading product value.",
      });
    } else if (item.feature === "monthly_charges") {
      actions.push({
        title: "Right-Size Their Plan",
        detail: "Suggest a lower tier temporarily so they downgrade instead of canceling.",
        reason: "Monthly cost is creating friction.",
      });
    } else if (item.feature === "tenure_months") {
      actions.push({
        title: "Early-Stage Check-In Call",
        detail: "Schedule a 10-minute success call to confirm they hit their first goal.",
        reason: "Newer customers are still deciding whether to stay.",
      });
    }
  }

  if (actions.length === 0 || tier === "LOW") {
    return [
      {
        title: "Healthy Account — Nurture",
        detail: "No urgent intervention needed. Consider asking for a referral or case study.",
        reason: "Positive engagement is keeping retention strong.",
      },
    ];
  }
  return actions;
}

export default function ChurnGuardPage() {
  const [accountName, setAccountName] = useState("Acme Corp");
  const [tenure, setTenure] = useState(14);
  const [monthlyCharges, setMonthlyCharges] = useState(85);
  const [supportTickets, setSupportTickets] = useState(3);
  const [loginDays, setLoginDays] = useState(9);
  const [contractType, setContractType] = useState(0);
  const [paymentDelays, setPaymentDelays] = useState(1);

  const [result, setResult] = useState<PredictionResult | null>(null);
  const [watchlist, setWatchlist] = useState<SavedAccount[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function runPrediction() {
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tenure_months: tenure,
          monthly_charges: monthlyCharges,
          support_tickets: supportTickets,
          login_days_last_30: loginDays,
          contract_type: contractType,
          payment_delays: paymentDelays,
        }),
      });
      if (!res.ok) throw new Error("Prediction API error");
      const data: PredictionResult = await res.json();
      setResult(data);
    } catch {
      setError("Could not reach FastAPI backend on http://127.0.0.1:8000");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    const timer = setTimeout(() => {
      runPrediction();
    }, 150);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tenure, monthlyCharges, supportTickets, loginDays, contractType, paymentDelays]);

  function saveToWatchlist() {
    if (!result) return;
    const topDriver =
      result.shap_explanations.find((s) => s.direction === "increases_risk")?.label ??
      "None (Healthy)";
    const entry: SavedAccount = {
      id: Date.now(),
      name: accountName.trim() || `Customer #${watchlist.length + 1}`,
      probability: result.churn_probability,
      risk_tier: result.risk_tier,
      top_driver: topDriver,
      tenure,
      monthlyCharges,
      supportTickets,
      loginDays,
      contractType,
      paymentDelays,
    };
    setWatchlist((prev) => [entry, ...prev]);
  }

  function loadAccount(acc: SavedAccount) {
    setAccountName(acc.name);
    setTenure(acc.tenure);
    setMonthlyCharges(acc.monthlyCharges);
    setSupportTickets(acc.supportTickets);
    setLoginDays(acc.loginDays);
    setContractType(acc.contractType);
    setPaymentDelays(acc.paymentDelays);
  }

  const maxImpact = result
    ? Math.max(...result.shap_explanations.map((x) => Math.abs(x.impact)), 0.01)
    : 1;

  const playbook = result ? getActionPlaybook(result.shap_explanations, result.risk_tier) : [];

  return (
    <main className="min-h-screen p-4 md:p-8 relative">
      {/* Abstract Background */}
      <div className="fixed inset-0 -z-10 overflow-hidden bg-black">
        <div className="absolute inset-0 bg-grid opacity-70" />
        <div className="absolute -top-44 left-1/2 -translate-x-1/2 w-[820px] h-[500px] rounded-full bg-white/[0.07] blur-[140px]" />
        <div className="absolute bottom-[-180px] left-[-100px] w-[500px] h-[500px] rounded-full bg-white/[0.04] blur-[130px]" />
      </div>

      <div className="max-w-6xl mx-auto space-y-6">
        {/* Header */}
        <header className="glass-card rounded-2xl px-6 py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="w-2 h-2 rounded-full bg-white shadow-[0_0_12px_#fff]" />
              <h1 className="text-xl font-semibold tracking-tight text-white">
                ChurnGuard AI
              </h1>
            </div>
            <p className="text-xs text-zinc-400 mt-0.5">
              Predict which customers might cancel, see why, and test fixes before reaching out.
            </p>
          </div>
          <span className="text-[11px] font-mono uppercase tracking-[0.18em] px-3 py-1 rounded-full border border-white/15 text-zinc-300 w-fit">
            {loading ? "Scoring..." : "Live XGBoost + SHAP"}
          </span>
        </header>

        {error && (
          <div className="text-xs text-white bg-white/10 border border-white/25 rounded-xl px-4 py-3">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Panel: Customer Controls */}
          <section className="lg:col-span-5 glass-card rounded-2xl p-6 space-y-5">
            <div className="flex items-center justify-between">
              <p className="text-[11px] uppercase tracking-[0.2em] text-zinc-400">
                Customer Profile
              </p>
              <button
                type="button"
                onClick={saveToWatchlist}
                className="text-[11px] px-3 py-1 rounded-lg neon-white-btn font-semibold"
              >
                + Save to Watchlist
              </button>
            </div>

            <input
              type="text"
              value={accountName}
              onChange={(e) => setAccountName(e.target.value)}
              placeholder="Customer / Account Name"
              className="w-full px-3.5 py-2 text-sm rounded-xl bg-black/60 border border-white/15 text-white placeholder-zinc-500 focus:outline-none focus:border-white"
            />

            {/* Sliders */}
            <div className="space-y-4">
              <div>
                <div className="flex justify-between text-xs mb-1.5">
                  <span className="text-zinc-300">Tenure</span>
                  <span className="font-mono text-white">{tenure} months</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={72}
                  value={tenure}
                  onChange={(e) => setTenure(Number(e.target.value))}
                  className="w-full neon-slider"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1.5">
                  <span className="text-zinc-300">Monthly Charges</span>
                  <span className="font-mono text-white">${monthlyCharges}</span>
                </div>
                <input
                  type="range"
                  min={20}
                  max={120}
                  value={monthlyCharges}
                  onChange={(e) => setMonthlyCharges(Number(e.target.value))}
                  className="w-full neon-slider"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1.5">
                  <span className="text-zinc-300">Support Tickets</span>
                  <span className="font-mono text-white">{supportTickets}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={10}
                  value={supportTickets}
                  onChange={(e) => setSupportTickets(Number(e.target.value))}
                  className="w-full neon-slider"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1.5">
                  <span className="text-zinc-300">Active Days (Last 30d)</span>
                  <span className="font-mono text-white">{loginDays} days</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={30}
                  value={loginDays}
                  onChange={(e) => setLoginDays(Number(e.target.value))}
                  className="w-full neon-slider"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1.5">
                  <span className="text-zinc-300">Payment Delays</span>
                  <span className="font-mono text-white">{paymentDelays}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={6}
                  value={paymentDelays}
                  onChange={(e) => setPaymentDelays(Number(e.target.value))}
                  className="w-full neon-slider"
                />
              </div>
            </div>

            {/* Contract Type */}
            <div>
              <p className="text-xs text-zinc-300 mb-2">Contract Type</p>
              <div className="grid grid-cols-3 gap-2">
                {CONTRACT_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setContractType(opt.value)}
                    className={`py-2 text-xs rounded-xl border transition ${
                      contractType === opt.value
                        ? "bg-white text-black border-white font-semibold"
                        : "bg-black/50 border-white/15 text-zinc-400 hover:border-white/35"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            {/* What-If Simulator Buttons */}
            <div className="pt-3 border-t border-white/10 space-y-2">
              <p className="text-[10px] uppercase tracking-[0.2em] text-zinc-500">
                What-If Simulator (Test a Fix)
              </p>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setSupportTickets(0)}
                  className="py-1.5 text-[11px] rounded-lg border border-white/15 text-zinc-300 hover:border-white/40 transition"
                >
                  Resolve All Tickets
                </button>
                <button
                  type="button"
                  onClick={() => setContractType(1)}
                  className="py-1.5 text-[11px] rounded-lg border border-white/15 text-zinc-300 hover:border-white/40 transition"
                >
                  Upgrade to 1-Year
                </button>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setAccountName("At-Risk Demo");
                    setTenure(3);
                    setMonthlyCharges(112);
                    setSupportTickets(6);
                    setLoginDays(2);
                    setContractType(0);
                    setPaymentDelays(3);
                  }}
                  className="py-1.5 text-[11px] rounded-lg border border-white/10 text-zinc-500 hover:text-white transition"
                >
                  Load At-Risk Demo
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setAccountName("Loyal Demo");
                    setTenure(54);
                    setMonthlyCharges(45);
                    setSupportTickets(0);
                    setLoginDays(26);
                    setContractType(2);
                    setPaymentDelays(0);
                  }}
                  className="py-1.5 text-[11px] rounded-lg border border-white/10 text-zinc-500 hover:text-white transition"
                >
                  Load Loyal Demo
                </button>
              </div>
            </div>
          </section>

          {/* Right Panel: Diagnosis, Playbook & SHAP Breakdown */}
          <section className="lg:col-span-7 space-y-6">
            {/* Risk Score Card */}
            <div className="glass-card rounded-2xl p-6 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
              <div>
                <p className="text-[11px] uppercase tracking-[0.2em] text-zinc-400">
                  Cancellation Risk · {accountName || "Unnamed Account"}
                </p>
                <p className="text-5xl font-semibold font-mono text-white mt-2 tabular-nums">
                  {result ? `${result.churn_probability.toFixed(1)}%` : "—"}
                </p>
                <p className="text-xs text-zinc-400 mt-1">
                  {result?.prediction ?? "Adjust profile to calculate risk"}
                </p>
              </div>
              {result && (
                <div
                  className={`px-5 py-2.5 rounded-xl border text-xs font-mono tracking-[0.2em] uppercase w-fit ${
                    result.risk_tier === "HIGH"
                      ? "bg-white text-black border-white font-bold shadow-[0_0_24px_rgba(255,255,255,0.35)]"
                      : result.risk_tier === "MEDIUM"
                      ? "bg-white/15 text-white border-white/40"
                      : "bg-black/60 text-zinc-400 border-white/15"
                  }`}
                >
                  {result.risk_tier} RISK
                </div>
              )}
            </div>

            {/* Recommended Action Playbook */}
            <div className="glass-card rounded-2xl p-6">
              <p className="text-[11px] uppercase tracking-[0.2em] text-zinc-400 mb-4">
                Recommended Retention Actions
              </p>
              <div className="space-y-3">
                {playbook.map((act, idx) => (
                  <div
                    key={idx}
                    className="bg-black/50 border border-white/15 rounded-xl px-4 py-3"
                  >
                    <p className="text-sm font-semibold text-white">{act.title}</p>
                    <p className="text-xs text-zinc-300 mt-0.5">{act.detail}</p>
                    <p className="text-[11px] text-zinc-500 mt-1">Why: {act.reason}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Plain-English SHAP Attribution */}
            <div className="glass-card rounded-2xl p-6">
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1 mb-5">
                <p className="text-[11px] uppercase tracking-[0.2em] text-zinc-400">
                  Why the AI Predicted This (SHAP)
                </p>
                <span className="text-[11px] text-zinc-500">
                  Bright bar = pushes risk up · Dim bar = keeps them loyal
                </span>
              </div>

              <div className="space-y-4">
                {result?.shap_explanations.map((item) => {
                  const widthPct = Math.min(100, (Math.abs(item.impact) / maxImpact) * 100);
                  const increases = item.direction === "increases_risk";

                  return (
                    <div key={item.feature}>
                      <div className="flex justify-between text-xs mb-1.5">
                        <span className="text-zinc-200">{item.label}</span>
                        <span className="font-mono text-zinc-400 tabular-nums">
                          {increases ? "↑ Pushes risk up" : "↓ Pulls risk down"} (
                          {increases ? "+" : ""}
                          {item.impact.toFixed(2)})
                        </span>
                      </div>
                      <div className="w-full h-2.5 rounded-full bg-white/[0.06] overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${
                            increases
                              ? "bg-white shadow-[0_0_12px_rgba(255,255,255,0.65)]"
                              : "bg-zinc-600"
                          }`}
                          style={{ width: `${widthPct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </section>
        </div>

        {/* Saved Watchlist Table */}
        {watchlist.length > 0 && (
          <section className="glass-card rounded-2xl p-6">
            <p className="text-[11px] uppercase tracking-[0.2em] text-zinc-400 mb-4">
              Saved Customer Watchlist ({watchlist.length})
            </p>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-white/10 text-zinc-500 uppercase tracking-wider">
                    <th className="pb-2.5">Account</th>
                    <th className="pb-2.5">Churn Risk</th>
                    <th className="pb-2.5">Status</th>
                    <th className="pb-2.5">Top Risk Driver</th>
                    <th className="pb-2.5 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/10">
                  {watchlist.map((acc) => (
                    <tr key={acc.id} className="text-zinc-200">
                      <td className="py-3 font-medium text-white">{acc.name}</td>
                      <td className="py-3 font-mono tabular-nums">
                        {acc.probability.toFixed(1)}%
                      </td>
                      <td className="py-3">{acc.risk_tier}</td>
                      <td className="py-3 text-zinc-400">{acc.top_driver}</td>
                      <td className="py-3 text-right">
                        <button
                          onClick={() => loadAccount(acc)}
                          className="text-white underline hover:text-zinc-300"
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </div>
    </main>
  );
}