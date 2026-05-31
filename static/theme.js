(function () {
  const root = document.documentElement;
  const buttons = document.querySelectorAll(".theme-toggle");

  function applyTheme(theme) {
    const isDark = theme === "dark";
    root.dataset.theme = theme;

    buttons.forEach((button) => {
      const label = button.querySelector(".theme-label");
      button.setAttribute("aria-label", isDark ? "Activer le mode clair" : "Activer le mode sombre");
      button.setAttribute("title", isDark ? "Mode clair" : "Mode sombre");
      if (label) {
        label.textContent = isDark ? "Mode clair" : "Mode sombre";
      }
    });
  }

  const savedTheme = localStorage.getItem("theme");
  const initialTheme = savedTheme || root.dataset.theme || "light";
  applyTheme(initialTheme);

  buttons.forEach((button) => {
    button.addEventListener("click", () => {
      const nextTheme = root.dataset.theme === "dark" ? "light" : "dark";
      localStorage.setItem("theme", nextTheme);
      applyTheme(nextTheme);
    });
  });
})();
