import react from "@astrojs/react";
import sitemap from "@astrojs/sitemap";
import { defineConfig, fontProviders } from "astro/config";

// Vercel says where the site will live. SITE_URL wins, for a domain of its own or another host.
const host = process.env.VERCEL_PROJECT_PRODUCTION_URL;
const site = process.env.SITE_URL ?? (host ? `https://${host}` : "http://localhost:4321");

interface LocalVariant {
  weight: string;
  style: "normal";
  src: [string];
}
const face = (file: string): { variants: [LocalVariant] } => ({
  variants: [{ weight: "100 900", style: "normal", src: [`./src/assets/${file}.woff2`] }],
});

export default defineConfig({
  site,
  trailingSlash: "never",
  build: { format: "file", inlineStylesheets: "always" },
  integrations: [react(), sitemap()],
  markdown: { syntaxHighlight: false },
  // Its entry imports a stylesheet, which Node cannot load by itself.
  vite: { plugins: [{ name: "bundle-scritto", configEnvironment: () => ({ resolve: { noExternal: [/^@scritto\//] } }) }] },
  devToolbar: { enabled: false },
  fonts: [
    {
      provider: fontProviders.local(),
      name: "Geist",
      cssVariable: "--sans",
      fallbacks: ["Arial", "sans-serif"],
      options: face("geist"),
    },
    {
      provider: fontProviders.local(),
      name: "Geist Mono",
      cssVariable: "--mono",
      fallbacks: ["Courier New", "monospace"],
      options: face("geist-mono"),
    },
  ],
});
