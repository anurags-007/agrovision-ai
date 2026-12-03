import React, { createContext, useContext, useEffect, useState } from "react";
import { api, getStoredToken, hasSessionHint, setStoredToken, tryRefreshAccessToken } from "../services/api";
import type { User } from "../types/api";

interface AuthContextValue {
  user: User | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<User>;
  register: (email: string, fullName: string, password: string) => Promise<User>;
  logout: () => void;
  refreshUser: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    const hydrate = async () => {
      try {
        if (getStoredToken()) {
          const u = await api.me();
          if (active) setUser(u);
          return;
        }
        if (hasSessionHint()) {
          const refreshed = await tryRefreshAccessToken();
          if (refreshed && active) {
            setUser(refreshed.user);
          }
        }
      } catch {
        setStoredToken(null);
        if (active) setUser(null);
      } finally {
        if (active) setLoading(false);
      }
    };
    hydrate();
    return () => {
      active = false;
    };
  }, []);

  const login = async (email: string, password: string): Promise<User> => {
    const res = await api.login({ email, password });
    setStoredToken(res.access_token);
    setUser(res.user);
    return res.user;
  };

  const register = async (
    email: string,
    fullName: string,
    password: string
  ): Promise<User> => {
    const res = await api.register({ email, full_name: fullName, password });
    setStoredToken(res.access_token);
    setUser(res.user);
    return res.user;
  };

  const refreshUser = async (): Promise<void> => {
    const u = await api.me();
    setUser(u);
  };

  const logout = () => {
    api.logout().catch(() => {});
    setStoredToken(null);
    setUser(null);
  };

  return (
    <AuthContext.Provider value={{ user, loading, login, register, logout, refreshUser }}>
      {children}
    </AuthContext.Provider>
  );
}

// eslint-disable-next-line react-refresh/only-export-components
export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
