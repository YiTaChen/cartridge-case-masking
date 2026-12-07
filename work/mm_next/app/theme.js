"use strict";

(() => {
  const key = "cartridge-mask-theme";
  const root = document.documentElement;
  let savedTheme;
  try {
    savedTheme = localStorage.getItem(key);
  } catch {
    // The toggle can still apply for the current page.
  }
  root.dataset.theme = savedTheme === "dark" ? "dark" : "light";

  document.addEventListener("DOMContentLoaded", () => {
    const toggle = document.getElementById("theme-toggle");
    const apply = theme => {
      root.dataset.theme = theme === "dark" ? "dark" : "light";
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
