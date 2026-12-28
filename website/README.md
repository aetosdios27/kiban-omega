# The kiban-omega website

Static pages made with [Astro](https://astro.build), with a few React islands for the parts you can play with. Nothing here touches the Rust workspace.

```sh
npm install
npm run dev      # http://localhost:4321
npm run verify   # types, lint, tests and the production build
```

## Where things are

| | |
|---|---|
| `src/data/bench.ts` | Every number on the site, copied from `BENCHMARKS.md`. Change them there first |
| `src/data/site.ts` | The version and every link |
| `src/lib/` | What the demos compute: GF(2⁸) parity, LtHash, hyperbolic distance, and the machine you can cut the power of. Tested by `lib.test.ts` |
| `src/components/home/` | The sections of the front page |
| `src/pages/infinity.astro` | The article |
| `src/styles/global.css` | Colors, the grid, and everything shared |

After a release, change `VERSION` in `src/data/site.ts`.

## Deploy

On Vercel, set the root directory of the project to `website`. The rest is in `vercel.json`, which also skips the build when nothing in this folder changed. Set `SITE_URL` to the final address, such as `https://example.com`, so that search engines and link previews get it. Any other static host works too: serve `dist/`.

Licenses of the code and fonts it ships are in `public/licenses.txt`.
