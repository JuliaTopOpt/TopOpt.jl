(function () {
  function initMobileNav() {
    var burger = document.querySelector(".navbar-toggler");
    var sidebar = document.getElementById("quarto-sidebar");
    var toggle = document.querySelector(".quarto-btn-toggle");
    if (!burger || !sidebar || !toggle) return;

    var mq = window.matchMedia("(max-width: 991.98px)");
    function sync() {
      var open = sidebar.classList.contains("show");
      burger.setAttribute("aria-expanded", open ? "true" : "false");
      burger.setAttribute("aria-label", open ? "Close chapter navigation" : "Open chapter navigation");
    }

    var menu = sidebar.querySelector(".sidebar-menu-container");
    if (menu && !sidebar.querySelector(".mobile-site-links")) {
      var navLinks = document.querySelectorAll("#navbarCollapse .navbar-nav .nav-link");
      if (navLinks.length) {
        var box = document.createElement("div");
        box.className = "mobile-site-links";
        navLinks.forEach(function (source) {
          var link = document.createElement("a");
          link.href = source.getAttribute("href");
          link.textContent = source.textContent.trim();
          box.appendChild(link);
        });
        menu.insertBefore(box, menu.firstElementChild);
      }
    }

    burger.removeAttribute("data-bs-toggle");
    burger.removeAttribute("data-bs-target");
    burger.setAttribute("aria-controls", "quarto-sidebar");
    burger.addEventListener("click", function (e) {
      e.preventDefault();
      e.stopImmediatePropagation();
      if (!mq.matches) return;
      toggle.click();
    }, true);

    sidebar.addEventListener("shown.bs.collapse", sync);
    sidebar.addEventListener("hidden.bs.collapse", sync);
    if (mq.addEventListener) {
      mq.addEventListener("change", function () {
        if (!mq.matches && sidebar.classList.contains("show")) toggle.click();
        sync();
      });
    }
    sync();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initMobileNav);
  } else {
    initMobileNav();
  }
})();
