// Runs dist/g2p.wasm. Web standards only: the caller supplies the bytes of the WASM file and of a pack.
type Exports = {
  memory: WebAssembly.Memory;
  __wasm_call_ctors?(): void;
  blood_alloc(n: number, align: number): number;
  blood_free(p: number, n: number): void;
  g2p_load(p: number, n: number): bigint;
  g2p_error(p: number, n: number, out: number, room: number): number;
  g2p_ipa(pack: bigint, p: number, n: number, out: number, room: number): number;
};

export class G2P {
  #x: Exports;
  #pack = 0n;
  #out = 0;
  #room = 0;

  private constructor(x: Exports) { this.#x = x; this.#grow(4096); }

  static async load(wasm: BufferSource, pack: Uint8Array): Promise<G2P> {
    const x = (await WebAssembly.instantiate(wasm, {})).instance.exports as Exports;
    x.__wasm_call_ctors?.();
    const g = new G2P(x);
    g.#with(pack, (p, n) => {
      g.#pack = x.g2p_load(p, n);
      if (g.#pack === 0n) throw new Error(`pack refused: ${g.#take((out, room) => x.g2p_error(p, n, out, room))}`);
    });
    return g;
  }

  /** The phones of a text. Numbers are read where the pack has rules for them. */
  ipa(text: string): string {
    return this.#with(new TextEncoder().encode(text), (p, n) => {
      if (this.#room < 8 * n) this.#grow(8 * n); // more than any language needs, so that nothing is read twice
      return this.#take((out, room) => this.#x.g2p_ipa(this.#pack, p, n, out, room));
    });
  }

  /** Lends the bytes to the engine for one call. */
  #with<T>(bytes: Uint8Array, use: (p: number, n: number) => T): T {
    const size = Math.max(1, bytes.length);
    const p = this.#x.blood_alloc(size, 16) >>> 0;
    new Uint8Array(this.#x.memory.buffer, p, bytes.length).set(bytes);
    const result = use(p, bytes.length);
    this.#x.blood_free(p, size);
    return result;
  }

  /** What a call writes. It gives the length, and writes nothing if there is not enough room. */
  #take(call: (out: number, room: number) => number): string {
    let n = call(this.#out, this.#room) >>> 0;
    if (n > this.#room) {
      this.#grow(n);
      n = call(this.#out, this.#room) >>> 0;
    }
    return new TextDecoder().decode(new Uint8Array(this.#x.memory.buffer, this.#out, n));
  }

  #grow(room: number): void {
    if (this.#room > 0) this.#x.blood_free(this.#out, this.#room);
    this.#out = this.#x.blood_alloc(room, 16) >>> 0;
    this.#room = room;
  }
}
