import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";
import { dirOf, translations, type Dict, type Lang } from "./i18n";

export type Theme = "light" | "dark";

interface Preferences {
  lang: Lang;
  dir: "ltr" | "rtl";
  setLang: (lang: Lang) => void;
  toggleLanguage: () => void;
  theme: Theme;
  setTheme: (theme: Theme) => void;
  toggleTheme: () => void;
  t: Dict;
}

const PreferencesContext = createContext<Preferences | null>(null);

function readStored(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function storeValue(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Storage unavailable (e.g. private mode): preferences simply do not persist.
  }
}

function initialLang(): Lang {
  return readStored("basira-lang") === "ar" ? "ar" : "en";
}

function initialTheme(): Theme {
  const stored = readStored("basira-theme");
  if (stored === "dark" || stored === "light") return stored;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

/**
 * Dashboard-scoped preferences: language (`en`/`ar`) and theme
 * (`light`/`dark`). State lives only inside the dashboard React tree;
 * App applies `lang`/`dir`/`data-theme` to its own root element, so
 * nothing leaks outside the dashboard. The connection-status layer
 * (`connection.ts`) is consumed unchanged by these preferences.
 */
export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(initialLang);
  const [theme, setThemeState] = useState<Theme>(initialTheme);

  const setLang = useCallback((next: Lang) => {
    setLangState(next);
    storeValue("basira-lang", next);
  }, []);
  const toggleLanguage = useCallback(() => {
    setLang(lang === "ar" ? "en" : "ar");
  }, [lang, setLang]);

  const setTheme = useCallback((next: Theme) => {
    setThemeState(next);
    storeValue("basira-theme", next);
  }, []);
  const toggleTheme = useCallback(() => {
    setTheme(theme === "dark" ? "light" : "dark");
  }, [theme, setTheme]);

  const value = useMemo<Preferences>(
    () => ({
      lang,
      dir: dirOf(lang),
      setLang,
      toggleLanguage,
      theme,
      setTheme,
      toggleTheme,
      t: translations[lang],
    }),
    [lang, theme, setLang, toggleLanguage, setTheme, toggleTheme],
  );

  return <PreferencesContext.Provider value={value}>{children}</PreferencesContext.Provider>;
}

export function usePreferences(): Preferences {
  const context = useContext(PreferencesContext);
  if (!context) {
    throw new Error("usePreferences must be used inside <PreferencesProvider>");
  }
  return context;
}
