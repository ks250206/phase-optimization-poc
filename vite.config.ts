import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig, lazyPlugins } from "vite-plus";

// GitHub Pages project site base. Override with BASE_PATH=/ for local root hosting.
const base = process.env.BASE_PATH ?? "/phase-optimization-poc/";

export default defineConfig({
  base,
  build: {
    outDir: "dist",
    target: "es2023",
    chunkSizeWarningLimit: 1200,
  },
  worker: {
    format: "es",
  },
  fmt: {
    ignorePatterns: ["DESIGN.md", "dist/**", "pnpm-lock.yaml"],
  },
  lint: {
    plugins: ["react", "typescript", "oxc"],
    ignorePatterns: ["dist/**"],
    rules: {
      "react/rules-of-hooks": "error",
      "react/only-export-components": ["warn", { allowConstantExport: true }],
      "vite-plus/prefer-vite-plus-imports": "error",
    },
    options: {
      typeAware: true,
      typeCheck: true,
    },
    jsPlugins: [{ name: "vite-plus", specifier: "vite-plus/oxlint-plugin" }],
  },
  test: {
    include: ["tests/unit/**/*.test.ts", "tests/integration/**/*.test.ts"],
    environment: "node",
    testTimeout: 60_000,
  },
  plugins: lazyPlugins(() => [react(), tailwindcss()]),
});
