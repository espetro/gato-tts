import type { Item, Mark, Marks, Sheet } from "./sheet.ts";

export type Store = Pick<Storage, "getItem" | "setItem" | "removeItem">;
type Kept = { sheet: Sheet; marks: Marks; note: string; at: number };

/** One speaker's work on one sheet. Every change is stored at once. */
export class Session {
  readonly sheet: Sheet;
  readonly #store: Store | undefined;
  marks: Marks = $state({});
  note = $state("");
  at = $state(0);
  /** False when the browser does not let us store anything. */
  saved = $state(true);

  constructor(sheet: Sheet, store?: Store, kept?: Kept) {
    this.sheet = sheet;
    this.#store = store;
    if (kept) Object.assign(this, { marks: kept.marks, note: kept.note, at: kept.at });
  }

  static key = (language: string): string => `phonebench-${language}`;

  static open(language: string, store: Store): Session | undefined {
    try {
      const kept = JSON.parse(store.getItem(Session.key(language)) ?? "null") as Kept | null;
      return kept ? new Session(kept.sheet, store, kept) : undefined;
    } catch {
      return undefined;
    }
  }

  get item(): Item | undefined { return this.sheet.items[this.at]; }
  get closed(): number { return this.sheet.items.filter((x) => this.#closed(x)).length; }
  get finished(): boolean { return this.closed === this.sheet.items.length; }
  mark(item: Item): Mark { return this.marks[item.id] ?? { words: {} }; }

  /** Puts a word right; undefined brings back the word as it was shown. */
  correct(item: Item, word: number, ipa: string | undefined): void {
    const words = { ...this.mark(item).words };
    if (ipa === undefined || ipa === item.ipa.split(" ")[word]) delete words[word];
    else words[word] = ipa;
    this.#set(item, { words });
  }

  /** Closes the present sentence and goes to the next open one. */
  close(how: "done" | "skipped"): void {
    const item = this.item;
    if (!item) return;
    this.#set(item, { words: this.mark(item).words, [how]: true });
    const n = this.sheet.items.length;
    for (let k = 1; k <= n; k++) if (!this.#closed(this.sheet.items[(this.at + k) % n]!)) return this.go((this.at + k) % n);
    this.go(n);
  }

  /** To a sentence, or past the last one, which is the end page. */
  go(at: number): void {
    this.at = Math.max(0, Math.min(at, this.sheet.items.length));
    this.keep();
  }

  keep(): void {
    try {
      this.#store?.setItem(Session.key(this.sheet.language), JSON.stringify({ sheet: this.sheet, marks: this.marks, note: this.note, at: this.at } satisfies Kept));
      this.saved = true;
    } catch {
      this.saved = false;
    }
  }

  #closed(item: Item): boolean { const m = this.marks[item.id]; return !!(m?.done || m?.skipped); }
  #set(item: Item, mark: Mark): void {
    this.marks[item.id] = mark;
    this.keep();
  }
}
