import astro from "eslint-plugin-astro";
import hooks from "eslint-plugin-react-hooks";
import { defineConfig } from "eslint/config";
import ts from "typescript-eslint";

export default defineConfig(
  { ignores: ["dist", ".astro", ".vercel", "node_modules"] },
  ...ts.configs.recommended,
  ...ts.configs.stylistic,
  ...astro.configs.recommended,
  { files: ["**/*.tsx"], ...hooks.configs.flat["recommended-latest"] },
);
