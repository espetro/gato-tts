export type SayOptions = { speed?: number };

/** Anything that can say sound symbols. */
export interface Voice {
  /** Settles when the voice can speak. */
  readonly ready: Promise<void>;
  /** Says the symbols and nothing else. A newer call stops an older one. */
  say(ipa: string, options?: SayOptions): Promise<void>;
  /** Makes something ready that will probably be said soon. */
  prepare(ipa: string, options?: SayOptions): void;
  stop(): void;
}
