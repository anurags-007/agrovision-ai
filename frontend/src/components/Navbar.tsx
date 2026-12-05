import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, NavLink, useNavigate } from "react-router-dom";
import { Globe, Leaf, LogOut, MailWarning, Menu, ShieldCheck, X } from "lucide-react";
import { useAuth } from "../context/AuthContext";

export function Navbar() {
  const { user, logout } = useAuth();
  const { t, i18n } = useTranslation();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);

  const handleLogout = () => {
    logout();
    setOpen(false);
    navigate("/");
  };

  const changeLang = (lang: string) => {
    i18n.changeLanguage(lang);
    localStorage.setItem("agrovision_lang", lang);
  };

  const navClass = ({ isActive }: { isActive: boolean }) =>
    `px-3 py-2 rounded-lg text-sm font-medium transition ${
      isActive
        ? "bg-brand-100 text-brand-800"
        : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
    }`;

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6 lg:px-8">
        <Link to="/" className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand-600 text-white shadow-sm">
            <Leaf className="h-5 w-5" />
          </div>
          <span className="text-lg font-bold tracking-tight text-slate-900">
            AgroVision <span className="text-brand-600">AI</span>
          </span>
        </Link>

        <nav className="hidden items-center gap-1 md:flex">
          {user ? (
            <>
              <NavLink to="/dashboard" className={navClass}>
                {t("nav.dashboard")}
              </NavLink>
              <NavLink to="/detect" className={navClass}>
                {t("nav.scan")}
              </NavLink>
              <NavLink to="/history" className={navClass}>
                {t("nav.history")}
              </NavLink>
              {(user.role === "agronomist" || user.role === "admin") && (
                <NavLink to="/reviews" className={navClass}>
                  {t("nav.reviews")}
                </NavLink>
              )}
              {user.role === "admin" && (
                <NavLink to="/admin" className={navClass}>
                  <span className="inline-flex items-center gap-1">
                    <ShieldCheck className="h-4 w-4" /> {t("nav.admin")}
                  </span>
                </NavLink>
              )}
              {user.email_verified === false && (
                <Link
                  to="/verify-email"
                  title="Verify your email address"
                  className="ml-1 inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-1 text-xs font-semibold text-amber-800 hover:bg-amber-200"
                >
                  <MailWarning className="h-3.5 w-3.5" /> Verify
                </Link>
              )}
              <div className="ml-2 flex items-center gap-2 border-l border-slate-200 pl-3">
                <div className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2 py-1 text-xs text-slate-600">
                  <Globe className="h-3.5 w-3.5" />
                  <select
                    id="nav-lang-select-auth"
                    name="language"
                    aria-label="Language"
                    value={i18n.language}
                    onChange={(e) => changeLang(e.target.value)}
                    className="bg-transparent font-medium focus:outline-none"
                  >
                    <option value="en">EN</option>
                    <option value="hi">हिंदी</option>
                    <option value="mr">मराठी</option>
                  </select>
                </div>
                <span className="text-xs font-medium text-slate-600">{user.full_name}</span>
                <button
                  onClick={handleLogout}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
                >
                  <LogOut className="h-3.5 w-3.5" /> {t("nav.logout")}
                </button>
              </div>
            </>
          ) : (
            <>
              <div className="mr-2 inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2 py-1 text-xs text-slate-600">
                <Globe className="h-3.5 w-3.5" />
                <select
                  id="nav-lang-select-guest"
                  name="language"
                  aria-label="Language"
                  value={i18n.language}
                  onChange={(e) => changeLang(e.target.value)}
                  className="bg-transparent font-medium focus:outline-none"
                >
                  <option value="en">EN</option>
                  <option value="hi">हिंदी</option>
                  <option value="mr">मराठी</option>
                </select>
              </div>
              <NavLink to="/login" className={navClass}>
                {t("nav.signIn")}
              </NavLink>
              <Link
                to="/register"
                className="ml-2 rounded-lg bg-brand-600 px-4 py-2 text-sm font-semibold text-white shadow-sm hover:bg-brand-700"
              >
                {t("nav.getStarted")}
              </Link>
            </>
          )}
        </nav>

        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-label="Toggle menu"
          aria-expanded={open}
          aria-controls="mobile-nav-menu"
          className="rounded-lg p-2 text-slate-600 hover:bg-slate-100 md:hidden"
        >
          {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {open && (
        <div id="mobile-nav-menu" className="border-t border-slate-200 bg-white px-4 py-3 md:hidden">
          <div className="flex flex-col gap-1.5">
            <select
              id="nav-lang-select-mobile"
              name="language"
              aria-label="Language mobile"
              value={i18n.language}
              onChange={(e) => changeLang(e.target.value)}
              className="mb-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium"
            >
              <option value="en">English (EN)</option>
              <option value="hi">हिंदी (HI)</option>
              <option value="mr">मराठी (MR)</option>
            </select>
            {user ? (
              <>
                <NavLink to="/dashboard" className={navClass} onClick={() => setOpen(false)}>
                  {t("nav.dashboard")}
                </NavLink>
                <NavLink to="/detect" className={navClass} onClick={() => setOpen(false)}>
                  {t("nav.scan")}
                </NavLink>
                <NavLink to="/history" className={navClass} onClick={() => setOpen(false)}>
                  {t("nav.history")}
                </NavLink>
                {(user.role === "agronomist" || user.role === "admin") && (
                  <NavLink to="/reviews" className={navClass} onClick={() => setOpen(false)}>
                    {t("nav.reviews")}
                  </NavLink>
                )}
                {user.role === "admin" && (
                  <NavLink to="/admin" className={navClass} onClick={() => setOpen(false)}>
                    {t("nav.admin")}
                  </NavLink>
                )}
                <button
                  onClick={handleLogout}
                  className="mt-2 flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-left text-sm font-medium text-slate-700"
                >
                  <LogOut className="h-4 w-4" /> {t("nav.logout")} ({user.full_name})
                </button>
              </>
            ) : (
              <>
                <NavLink to="/login" className={navClass} onClick={() => setOpen(false)}>
                  {t("nav.signIn")}
                </NavLink>
                <Link
                  to="/register"
                  onClick={() => setOpen(false)}
                  className="rounded-lg bg-brand-600 px-3 py-2 text-center text-sm font-semibold text-white"
                >
                  {t("nav.getStarted")}
                </Link>
              </>
            )}
          </div>
        </div>
      )}
    </header>
  );
}
