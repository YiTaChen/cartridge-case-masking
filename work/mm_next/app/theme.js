"use strict";

(() => {
  const key = "cartridge-mask-theme";
  const root = document.documentElement;
  const themeOrDefault = theme => theme === "light" ? "light" : "dark";
  let savedTheme;
  try {
    savedTheme = localStorage.getItem(key);
  } catch {
    // The toggle can still apply for the current page.
  }
  root.dataset.theme = themeOrDefault(savedTheme);

  document.addEventListener("DOMContentLoaded", () => {
    const toggle = document.getElementById("theme-toggle");
    const apply = theme => {
      root.dataset.theme = themeOrDefault(theme);
      toggle.setAttribute("aria-pressed", String(root.dataset.theme === "dark"));
    };
    apply(root.dataset.theme);
    toggle.addEventListener("click", () => {
      apply(root.dataset.theme === "dark" ? "light" : "dark");
      try {
        localStorage.setItem(key, root.dataset.theme);
      } catch {
        // Keep the active theme if the browser disallows saving it.
      }
    });
    window.addEventListener("storage", event => {
      if (event.key === key) apply(event.newValue);
    });
  });
})();
