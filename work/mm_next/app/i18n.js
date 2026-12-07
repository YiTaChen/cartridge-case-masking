"use strict";

window.I18n = (() => {
  const defaultLocale = "en";
  const sourceLocale = "zh-Hant";
  const storageKey = "cartridge-mask-language";
  const locales = new Map([[sourceLocale, null], ["en", 0], ["fr-CA", 1]]);
  const aliases = new Map([["zh", "zh-Hant"], ["en-CA", "en"], ["fr", "fr-CA"]]);
  const messages = new Map();
  const originalText = new WeakMap();
  const bindings = new WeakMap();
  const attributes = ["aria-label", "placeholder", "title", "alt"];
  let mounted = false;

  function supported(value) {
    return locales.has(value) ? value : aliases.get(value);
  }

  function readPreference() {
    try {
      return supported(localStorage.getItem(storageKey));
    } catch {
      return undefined;
    }
  }

  function remember(value) {
    try {
      localStorage.setItem(storageKey, value);
    } catch {
      // The current page still supports switching when browser storage is unavailable.
    }
  }

  const requestedLocale = supported(new URLSearchParams(location.search).get("lang"));
  let locale = requestedLocale || readPreference() || defaultLocale;
  if (requestedLocale) remember(locale);

  function t(source, variables = {}) {
    if (typeof source !== "string") return source ?? "";
    const translated = messages.get(source)?.[locales.get(locale)] ?? source;
    return translated.replace(/\{([a-z][a-z0-9_]*)\}/gi, (key, name) =>
      Object.hasOwn(variables, name) ? variables[name] : key);
  }

  function server(value, fallback = "") {
    if (!value) return t(fallback);
    return locale !== sourceLocale && /\p{Script=Han}/u.test(value) && !messages.has(value) && fallback
      ? t(fallback) : t(value);
  }

  function bind(element, source, variables) {
    bindings.set(element, {source, variables});
    element.setAttribute("data-i18n-bound", "");
    element.textContent = t(source, variables);
    return element;
  }

  function render() {
    document.documentElement.lang = locale;
    for (const element of document.querySelectorAll("[data-i18n]")) {
      if (!originalText.has(element)) originalText.set(element, element.dataset.i18n || element.textContent.trim());
      element.textContent = t(originalText.get(element));
    }
    for (const attribute of attributes) {
      const marker = "data-i18n-" + attribute;
      for (const element of document.querySelectorAll("[" + marker + "]")) {
        element.setAttribute(attribute, t(element.getAttribute(marker)));
      }
    }
    for (const element of document.querySelectorAll("[data-i18n-bound]")) {
      const binding = bindings.get(element);
      if (binding) element.textContent = t(binding.source, binding.variables);
    }
    for (const button of document.querySelectorAll("[data-language]")) {
      button.setAttribute("aria-pressed", String(button.dataset.language === locale));
    }
  }

  function setLanguage(value) {
    const next = supported(value);
    if (!next || next === locale) return;
    locale = next;
    remember(locale);
    const url = new URL(location.href);
    url.searchParams.set("lang", locale);
    history.replaceState(history.state, "", url);
    render();
    window.dispatchEvent(new CustomEvent("languagechange", {detail: {locale}}));
  }

  function mount() {
    if (!mounted) {
      mounted = true;
      document.addEventListener("click", event => {
        const button = event.target.closest?.("[data-language]");
        if (button) setLanguage(button.dataset.language);
      });
    }
    render();
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (!mounted) mount();
  }, {once: true});
  return {
    get locale() { return locale; },
    add(entries) {
      for (const [source, pair] of Object.entries(entries)) {
        if (!messages.has(source)) messages.set(source, pair);
      }
    },
    mount, setLanguage, t, server, bind
  };
})();
