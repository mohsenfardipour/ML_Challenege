# Architecture (short)

**Stack:** React 18 + TypeScript + Vite. IndexedDB through Dexie. Jalali dates via `jalaali-js`. Vazirmatn font bundled locally. Electron for the Windows app. No backend and no runtime network calls (the CSP blocks them, and Electron cancels every http(s) request).

**Layers**
- `src/lib/`: pure logic with no React and no DB. `scoring.ts` is the scoring engine (`scoreDay(day, rules)`). `logic.ts` has averages, the experience cycle and the streak/day-number suggestions. `dates.ts`/`format.ts` handle Jalali conversion, Saturday weeks and Persian digits. `export.ts` builds the CSV files and the "copy as text". `backup.ts` does JSON export, validation and an atomic restore. Covered by Vitest (`*.test.ts`), including a backup round-trip on fake-indexeddb.
- `src/db.ts`: the Dexie schema (settings, commitmentDefs, days, starExercises, experiences, dimensions, dimRatings) and the first-run seed from `src/defaults.ts`.
- `src/hooks.ts`: hash routing, live queries, and `useDay()`. That hook loads a day, keeps edits in memory and **autosaves 400 ms after the last change**, plus on unmount, when the tab is hidden and before closing. A day is written only after the first edit, so browsing never creates empty pages.
- `src/pages/` + `src/components/`: the screens. `dayParts.tsx` mirrors the paper form (action card, commitments table, score panel).

**Data safety rules**
- Dates are stored as Gregorian `YYYY-MM-DD` and shown as Jalali.
- Each day stores a **rules snapshot** (card maxima + commitment labels/points) from when it was created. Editing commitments in Settings never changes old scores unless you press "اعمال قوانین فعلی" on that day.
- Card scores are validated (whole numbers, 0..max) in the UI and clamped again in the engine.
- The app requests persistent storage. In Electron the app is served from `app://kimiagar`, a stable origin, so the database survives app updates. It lives in `%APPDATA%/Kimiagar`.

**Config without code:** the Star Rewriting texts are in `src/config/star.json`. Commitments, points, dimensions, card maxima and the experience interval are editable in Settings.

## Android app (`android/`)
- Native **Kotlin + Jetpack Compose**, minSdk 26, no INTERNET permission, `allowBackup=false` (nothing goes to Google cloud backup).
- `core/`: a plain-Kotlin port of the same rules (`Scoring`, `Logic`, `Jalali`, `Export`, `Backup`). Models use the same field names as the desktop app, so **the JSON backup file is identical** on both platforms. The Jalali port is checked against 60 dates produced by `jalaali-js`, and a real desktop backup is restored in a test.
- `data/Repo`: all data is one JSON document in private app storage, written with `AtomicFile` (crash-safe), 400 ms after the last change and always when the app goes to background. An unreadable file is never overwritten; a copy is kept.
- `ui/`: Compose screens mirroring the paper form. Star texts are read from the shared `src/config/star.json`.
- Tests: `./gradlew testDebugUnitTest` runs the 20 core tests plus 2 full UI flows (Robolectric).
- Signing: the key is **not in the repository**. Gradle reads `android/keystore.properties` and the `.jks` file it names; both are git-ignored and kept privately by the owner. Every version must use the same key to update the installed app. Without the files, builds fall back to that computer's debug key.

## iPhone (PWA)
- The same web app, installable from Safari (manifest, `apple-touch-icon`, standalone mode, safe areas, 16px inputs so iOS doesn't zoom while typing).
- `sw.js` is generated at build time (`vite.config.ts`) with the full list of built files. Everything is cached on install, so after one online visit the app works fully offline. A new build changes the cache name, which updates the app and removes the old cache.
- On iOS, files (backup/CSV) go through the share sheet (`navigator.share` with files: Save to Files / Telegram), because downloads are unreliable in home-screen apps. If iOS drops the tap permission while the file is being prepared, a second "ذخیره / ارسال فایل" button appears.
- Needs any static `https` host serving `kimiagar/dist`.

## Personal finance module (`src/finance/`, `src/pages/finance/`)
- Same local-first model: Dexie v3 adds `finAssets`, `finPrices`, `finLoans`, `finInstallments`, `finSnapshots`. All amounts are **toman**. Dates are ISO and shown as Jalali.
- `finance/calc.ts` holds the pure maths: asset value (manual, or quantity × shared price × factor such as 18/24 for gold), loan debt (known remaining, else principal marked «تخمینی»), net worth, upcoming/overdue installments, and paying an installment (which keeps `remaining`/`paidCount` in step). Tested with synthetic numbers only.
- Backups include the finance tables. Import merges them per record (the most recently edited version wins). A table **missing** from a file is never touched, so files from the Android app, older backups and finance-only files are all safe. Undo covers finance too.
- **Privacy:** real financial data never enters the repository or the published site. The owner's seed file is generated privately and imported on the device. `.gitignore` blocks seed files, bank statement samples and Telegram worker secrets.
- **Statements (phase 2):** `finance/xlsx.ts` is a minimal .xlsx reader (fflate unzip + DOM XML; shared/rich/inline strings, namespace prefixes) plus a CSV reader. The npm `xlsx` package was avoided because it's unmaintained and has known vulnerabilities. `finance/statements.ts` detects the format (Saman/Resalat, or a saved column mapping), finds columns **by header name**, converts rial → toman, removes Resalat's «_سند …» suffix, extracts the merchant, and categorises: learned rules → own-transfer detection (owner name, deposit charging) → seed rules → «سایر». The transaction id is a hash of account+date+time+amounts+balance, so re-importing overlapping statements never stores a row twice. `finance/importer.ts` (DB side) builds the preview, commits, updates the linked bank-balance asset, and learns rules (never touching rows categorised by hand).
