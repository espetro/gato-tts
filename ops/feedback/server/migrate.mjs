// Applies migrations/*.sql to a SQLite database for self-hosted deploys.
// Usage: node server/migrate.mjs /path/to/feedback.db

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";

const dbPath = process.argv[2];
if (!dbPath) {
  console.error("usage: node server/migrate.mjs <db-path>");
  process.exit(1);
}

const migrationsDir = fileURLToPath(new URL("../migrations", import.meta.url));
const db = new DatabaseSync(dbPath);
db.exec("PRAGMA journal_mode = WAL");
db.exec("PRAGMA foreign_keys = ON");

const files = readdirSync(migrationsDir)
  .filter((f) => /^\d+_.*\.sql$/.test(f))
  .sort();
for (const file of files) {
  const sql = readFileSync(join(migrationsDir, file), "utf8")
    .split("--> statement-breakpoint")
    .map((part) => part.trim())
    .filter(Boolean)
    .join(";\n");
  db.exec(`${sql};`);
  console.log(`applied ${file}`);
}
console.log(`migrations complete: ${dbPath}`);
