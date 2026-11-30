// Language switch for the Chinese book: map the current page to its /en/
// counterpart. Keep the path mapping in sync with books/en/lang-switch.js.
(function () {
  function counterpart(path) {
    return /\/$/.test(path)
      ? path + "en/"
      : path.replace(/\/([^/]*)$/, "/en/$1");
  }

  function init() {
    var bar = document.querySelector("#mdbook-menu-bar .right-buttons");
    if (!bar) return;
    var style = document.createElement("style");
    style.textContent =
      "#mdbook-menu-bar .lang-switch{display:inline-flex;align-items:center;" +
      "padding:0 .7em;margin-right:.3em;font-size:.9em;line-height:1.6;" +
      "color:inherit;text-decoration:none;border:1px solid currentColor;" +
      "border-radius:4px;opacity:.75}" +
      "#mdbook-menu-bar .lang-switch:hover{opacity:1}";
    document.head.appendChild(style);
    var link = document.createElement("a");
    link.className = "lang-switch";
    link.href = counterpart(location.pathname) + location.hash;
    link.textContent = "English";
    link.title = "Switch to English";
    link.setAttribute("aria-label", "Switch to English");
    bar.insertBefore(link, bar.firstChild);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
