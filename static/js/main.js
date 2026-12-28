/* DubSync AI — Shared Frontend UI Controls & Privacy Utilities (Prompt 6) */

(function () {
  function sanitizeUserError(message) {
    var fallback = "Your video could not be processed. Please try again.";
    if (!message) return fallback;
    var raw = String(message).trim();
    if (!raw) return fallback;
    var low = raw.toLowerCase();

    if (low.indexOf("no decodable speech") !== -1 || low.indexOf("no audible speech") !== -1) {
      return "Audio stream contained no decodable speech. Please provide a clear audio video.";
    }
    if (low.indexOf("no audio stream") !== -1) {
      return "Downloaded video contains no audio stream. Dubbing requires a video with spoken English audio.";
    }
    if (low.indexOf("only english") !== -1) {
      return "Only English source videos are supported.";
    }
    if ((low.indexOf("duration") !== -1 && (low.indexOf("exceed") !== -1 || low.indexOf("25 minute") !== -1 || low.indexOf("maximum") !== -1)) || low.indexOf("1500") !== -1) {
      return "The video exceeds the allowed duration.";
    }
    if ((low.indexOf("format") !== -1 || low.indexOf("extension") !== -1 || low.indexOf("content type") !== -1 || low.indexOf("mime") !== -1) &&
        (low.indexOf("unsupported") !== -1 || low.indexOf("invalid") !== -1 || low.indexOf("not supported") !== -1)) {
      return "The uploaded file format is not supported.";
    }
    if (low.indexOf("exceeds") !== -1 && (low.indexOf("size") !== -1 || low.indexOf("8 gb") !== -1 || low.indexOf("1 gb") !== -1 || low.indexOf("limit") !== -1)) {
      return "The uploaded file exceeds the maximum allowed size (8 GB).";
    }
    if (low.indexOf("insufficient server storage") !== -1 || low.indexOf("insufficient disk space") !== -1 || low.indexOf("enospc") !== -1 || low.indexOf("no space left") !== -1) {
      return "Insufficient disk space on the server to save this video.";
    }
    if (low.indexOf("file not found") !== -1 || low.indexOf("no longer available on disk") !== -1 || low.indexOf("file is missing") !== -1) {
      return "The video file could not be found on the server. Please upload or import it again.";
    }
    if (low.indexOf("corrupted") !== -1 || low.indexOf("could not be parsed as a valid video") !== -1 || low.indexOf("no readable video stream") !== -1) {
      return "The media file is corrupted or does not contain a readable video stream.";
    }
    if (low.indexOf("security token expired") !== -1 || low.indexOf("authentication expired") !== -1 || low.indexOf("authentication required") !== -1) {
      return "Authentication expired or required. Please refresh or sign in and try again.";
    }
    if (low.indexOf("upload stream was interrupted") !== -1 || low.indexOf("incomplete upload") !== -1 || low.indexOf("download interrupted") !== -1) {
      return "The upload or download was interrupted before completion. Please try again.";
    }
    if (low.indexOf("job creation failed") !== -1) {
      return "Job creation failed after validation. Please try again.";
    }
    if (low.indexOf("asr transcription failed") !== -1 || low.indexOf("speech recognition failed") !== -1) {
      return "Speech recognition failed while processing the audio track. Please try again.";
    }
    if (low.indexOf("audio extraction failed") !== -1) {
      return "Audio extraction failed while reading the video file. Please verify the file and try again.";
    }
    if (low.indexOf("merging of multiple formats") !== -1 || low.indexOf("ffmpeg is not installed") !== -1 || low.indexOf("ffmpeg failed") !== -1) {
      return "FFmpeg failed to merge or verify the video and audio streams from this URL. Please try again or upload the MP4 file directly.";
    }
    if (low.indexOf("not a bot") !== -1 || low.indexOf("bot verification") !== -1 || low.indexOf("captcha") !== -1) {
      return "YouTube temporarily requested bot verification for automated requests from this network. This does not necessarily mean the video is private. Please wait and try again later, or upload the MP4 file directly.";
    }
    if (low.indexOf("network timeout") !== -1 || low.indexOf("timed out") !== -1 || low.indexOf("connection error") !== -1) {
      return "Network timeout or connection error while fetching the video. Please try again.";
    }
    if (low.indexOf("extractor failed") !== -1) {
      return "The video extractor failed to read metadata or playable streams for this URL. Please verify the link or upload the MP4 file directly.";
    }
    if (low.indexOf("age-restricted") !== -1 || low.indexOf("members-only") !== -1 || low.indexOf("login-required") !== -1 || low.indexOf("requires authentication") !== -1) {
      return "This video is age-restricted, members-only, or login-required and cannot be imported.";
    }
    if (low.indexOf("is private") !== -1 || low.indexOf("private video") !== -1) {
      return "This video is private and cannot be imported.";
    }
    if (low.indexOf("invalid youtube url") !== -1 || low.indexOf("unsupported url") !== -1) {
      return raw;
    }
    if (low.indexOf("unavailable") !== -1 || low.indexOf("removed") !== -1 || low.indexOf("not found") !== -1 || low.indexOf("deleted") !== -1) {
      return "This video is unavailable, deleted, or could not be found at the provided URL.";
    }
    if (low.indexOf("unable to download") !== -1 || low.indexOf("download failure") !== -1) {
      return "Unable to download this video from the provided URL. Please check the link and try again, or upload the MP4 file directly.";
    }
    if (low.indexOf("unable to import this video") !== -1 || low.indexOf("failed to download") !== -1 || low.indexOf("yt-dlp") !== -1) {
      return "Unable to import this video from the provided URL. Please check the link and try again.";
    }

    var sensitive = [
      "traceback",
      "file \"",
      "c:\\",
      "/users/",
      "/home/",
      "cuda",
      "cudnn",
      "faster-whisper",
      "faster_whisper",
      "nllb",
      "wav2lip",
      "edgetts",
      "edge-tts",
      "gtts",
      "ffmpeg",
      "ffprobe",
      "runtimeerror",
      "valueerror",
      "oserror",
      "sqlite3",
      "exception",
      "pyannote",
      "librosa"
    ];
    for (var i = 0; i < sensitive.length; i++) {
      if (low.indexOf(sensitive[i]) !== -1) {
        return fallback;
      }
    }
    return raw.length > 240 ? raw.slice(0, 240) : raw;
  }

  window.DubSyncUI = {
    sanitizeUserError: sanitizeUserError
  };
})();

document.addEventListener("DOMContentLoaded", function () {
  // ------------------------------------------------------------------
  // 1. Light-First Theme Toggle (Light Default, Optional Dark Mode)
  // ------------------------------------------------------------------
  var themeButtons = document.querySelectorAll(".theme-toggle-trigger");
  var themeIcons = document.querySelectorAll(".theme-icon-el");

  function getSavedTheme() {
    try {
      if (localStorage.getItem("dubsync-theme") === "dark") {
        return "dark";
      }
    } catch (e) {}
    return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  }

  function applyTheme(theme, persist) {
    var isDark = theme === "dark";
    document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
    document.documentElement.classList.toggle("dark-theme", isDark);
    document.documentElement.classList.toggle("light-theme", !isDark);
    document.body.classList.toggle("dark-theme", isDark);
    document.body.classList.toggle("light-theme", !isDark);

    themeButtons.forEach(function (btn) {
      btn.setAttribute("aria-pressed", isDark ? "true" : "false");
      btn.setAttribute("aria-label", isDark ? "Switch to light theme" : "Switch to dark theme");
      btn.setAttribute("title", isDark ? "Switch to Light Theme" : "Switch to Dark Theme");
    });

    themeIcons.forEach(function (icon) {
      icon.classList.toggle("bi-sun", isDark);
      icon.classList.toggle("bi-moon-stars", !isDark);
    });

    if (persist) {
      try {
        localStorage.setItem("dubsync-theme", isDark ? "dark" : "light");
      } catch (e) {}
    }
  }

  applyTheme(getSavedTheme(), false);

  themeButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var isCurrentlyDark = document.documentElement.getAttribute("data-theme") === "dark";
      applyTheme(isCurrentlyDark ? "light" : "dark", true);
    });
  });

  // ------------------------------------------------------------------
  // 2. Sticky Navbar Scroll & Active Route Link Highlighting
  // ------------------------------------------------------------------
  var navbar = document.querySelector(".navbar-custom");
  function onScroll() {
    if (window.scrollY > 12) {
      navbar && navbar.classList.add("scrolled");
    } else {
      navbar && navbar.classList.remove("scrolled");
    }
  }
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });

  var currentPath = window.location.pathname || "/";
  document.querySelectorAll(".navbar-custom .nav-link[data-nav-key]").forEach(function (link) {
    var key = link.getAttribute("data-nav-key");
    var active = false;
    if (key === "home" && (currentPath === "/" || currentPath === "/home")) {
      active = !window.location.hash;
    } else if (key === "dashboard" && currentPath.indexOf("/dashboard") === 0) {
      active = true;
    } else if (key === "history" && currentPath.indexOf("/history") === 0) {
      active = true;
    } else if (key === "upload" && (currentPath.indexOf("/upload") === 0 || currentPath.indexOf("/new") === 0)) {
      active = true;
    } else if (key === "login" && currentPath.indexOf("/login") === 0) {
      active = true;
    } else if (key === "about" && currentPath.indexOf("/about") === 0) {
      active = true;
    }
    link.classList.toggle("active", active);
    if (active) {
      link.setAttribute("aria-current", "page");
    } else {
      link.removeAttribute("aria-current");
    }
  });

  // ------------------------------------------------------------------
  // 3. Password Visibility Toggle Controls
  // ------------------------------------------------------------------
  document.querySelectorAll(".password-toggle-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var targetSel = btn.getAttribute("data-target");
      var input = targetSel ? document.querySelector(targetSel) : null;
      if (!input) return;
      var show = input.getAttribute("type") === "password";
      input.setAttribute("type", show ? "text" : "password");
      btn.setAttribute("aria-pressed", show ? "true" : "false");
      btn.setAttribute("aria-label", show ? "Hide password" : "Show password");
      var icon = btn.querySelector("i");
      if (icon) {
        icon.classList.toggle("bi-eye", !show);
        icon.classList.toggle("bi-eye-slash", show);
      }
    });
  });

  // ------------------------------------------------------------------
  // 4. Form Submission Loading Feedback (Preserves Native Validation)
  // ------------------------------------------------------------------
  document.querySelectorAll("form[data-loading-form]").forEach(function (form) {
    form.addEventListener("submit", function () {
      if (typeof form.checkValidity === "function" && !form.checkValidity()) {
        return;
      }
      var submitBtn = form.querySelector('button[type="submit"]');
      if (!submitBtn || submitBtn.disabled) return;
      var loadingText = form.getAttribute("data-loading-text") || "Submitting...";
      submitBtn.disabled = true;
      submitBtn.innerHTML =
        '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>' +
        loadingText;
    });
  });
});
