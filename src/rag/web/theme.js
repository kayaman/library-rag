// Sets data-theme before first paint so there is no light-flash in dark mode.
// "system" (the default) leaves the attribute off and the media query decides.
(function () {
  try {
    var t = localStorage.getItem("rag.theme");
    if (t === "dark" || t === "light") document.documentElement.dataset.theme = t;
  } catch (e) { /* storage unavailable: stay on system */ }
})();
