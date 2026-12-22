// Emits browser-loadable ESM from src/verbalize (type stripping only, no dependencies) and prints the byte budget.
//   node scripts/build-verbalize.mjs [outDir]
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { brotliCompressSync, constants } from 'node:zlib';

const web = fileURLToPath(new URL('..', import.meta.url));

export function build(outDir = join(web, 'dist')) {
  mkdirSync(join(outDir, 'verbalize'), { recursive: true });
  mkdirSync(join(outDir, 'g2p'), { recursive: true });
  const files = [];
  const emit = (rel, code) => { writeFileSync(join(outDir, rel), code); files.push({ rel, code }); };
  for (const f of readdirSync(join(web, 'src/verbalize')).sort()) {
    const js = stripTypeScriptTypes(readFileSync(join(web, 'src/verbalize', f), 'utf8'))
      .replace(/(from '\.\/\w+)\.ts'/g, "$1.mjs'");
    emit(`verbalize/${f.replace(/\.ts$/, '.mjs')}`, js);
  }
  // en.ts reuses the number words of the G2P port
  emit('g2p/numwords.mjs', readFileSync(join(web, 'src/g2p/numwords.mjs'), 'utf8'));
  return files;
}

const brotli = (s) => brotliCompressSync(Buffer.from(s), { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }).length;

if (import.meta.url === pathToFileURL(resolve(process.argv[1] ?? '')).href) {
  const files = build(process.argv[2] && resolve(process.argv[2]));
  let raw = 0, br = 0;
  for (const { rel, code } of files) {
    const n = Buffer.byteLength(code), b = brotli(code);
    raw += n; br += b;
    console.log(`${String(n).padStart(6)} raw ${String(b).padStart(5)} br  ${rel}`);
  }
  console.log(`${String(raw).padStart(6)} raw ${String(br).padStart(5)} br  total, files compressed one by one`);
  console.log(`${' '.repeat(10)} ${String(brotli(files.map((f) => f.code).join('\n'))).padStart(5)} br  total as one bundle`);
}
