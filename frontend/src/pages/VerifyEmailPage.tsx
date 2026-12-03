import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { MailCheck } from "lucide-react";
import { api } from "../services/api";

export function VerifyEmailPage() {
  const navigate = useNavigate();
  const [token, setToken] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const handleVerify = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    setMsg(null);
    try {
      const res = await api.verifyEmail(token);
      setMsg(res.message);
      setTimeout(() => navigate("/dashboard"), 1000);
    } catch (error) {
      setErr(error instanceof Error ? error.message : "Verification failed.");
    }
  };

  const handleResend = async () => {
    setErr(null);
    try {
      const res = await api.resendVerification();
      setMsg(res.message);
    } catch (error) {
      setErr(error instanceof Error ? error.message : "Could not resend verification.");
    }
  };

  return (
    <div className="flex min-h-[calc(100vh-4rem)] items-center justify-center bg-slate-50 px-4 py-12">
      <div className="w-full max-w-md rounded-2xl border border-slate-200 bg-white p-8 shadow-sm">
        <div className="flex flex-col items-center text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-brand-100 text-brand-700">
            <MailCheck className="h-6 w-6" />
          </div>
          <h1 className="mt-4 text-2xl font-bold text-slate-900">Verify Your Email</h1>
        </div>
        {msg && (
          <div className="mt-4 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
            {msg}
          </div>
        )}
        {err && (
          <div className="mt-4 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
            {err}
          </div>
        )}
        <form onSubmit={handleVerify} className="mt-6 space-y-4">
          <input
            type="text"
            required
            placeholder="Paste verification token"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm"
          />
          <button
            type="submit"
            className="w-full rounded-xl bg-brand-600 py-2.5 text-sm font-semibold text-white hover:bg-brand-700"
          >
            Verify Email
          </button>
        </form>
        <button
          type="button"
          onClick={handleResend}
          className="mt-4 w-full text-center text-xs font-semibold text-brand-700 hover:underline"
        >
          Resend verification email
        </button>
      </div>
    </div>
  );
}
