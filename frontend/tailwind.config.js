/** @type {import('tailwindcss').Config} */
export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx,js,jsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
      },
      fontWeight: {
        "500": "500",
        "600": "600",
        "700": "700",
        "800": "800",
        "900": "900",
      },
      colors: {
        bg: {
          base:    "#0a0a14",
          surface: "#12121f",
          elevated:"#1a1a2e",
          border:  "#2a2a44",
        },
        brand: {
          DEFAULT: "#6c63ff",
          light:   "#9b8cff",
          dark:    "#4a3fd4",
          glow:    "rgba(108,99,255,0.25)",
        },
        accent: {
          teal:    "#1abc9c",
          amber:   "#f39c12",
          red:     "#e74c3c",
          green:   "#27ae60",
          blue:    "#2d9cdb",
        },
        muted: {
          DEFAULT: "#8888aa",
          dim:     "#555577",
          bright:  "#a0a0c8",
          white:   "#e8e8ff",
        },
      },
      borderRadius: {
        xl:  "14px",
        "2xl":"20px",
      },
      boxShadow: {
        brand:  "0 0 24px rgba(108,99,255,0.35)",
        glow:   "0 0 40px rgba(108,99,255,0.2)",
        card:   "0 4px 24px rgba(0,0,0,0.4)",
      },
      keyframes: {
        "fade-in": { from: { opacity: "0", transform: "translateY(8px)" }, to: { opacity: "1", transform: "translateY(0)" }},
        "slide-up":{ from: { opacity: "0", transform: "translateY(20px)" }, to: { opacity: "1", transform: "translateY(0)" }},
        pulse:     { "0%,100%": { opacity: "1" }, "50%": { opacity: "0.5" }},
      },
      animation: {
        "fade-in":  "fade-in 0.4s ease forwards",
        "slide-up": "slide-up 0.5s cubic-bezier(0.16,1,0.3,1) forwards",
        "pulse":    "pulse 2s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};
