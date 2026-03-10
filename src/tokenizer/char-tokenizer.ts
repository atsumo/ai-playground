// Character-level tokenizer: each unique character maps to a token ID
import type { Tokenizer } from './tokenizer.js';

export class CharTokenizer implements Tokenizer {
  private charToId: Map<string, number>;
  private idToChar: string[];

  constructor(corpus: string) {
    // Collect unique characters and sort for deterministic ordering
    const chars = [...new Set(corpus)].sort();
    this.idToChar = chars;
    this.charToId = new Map(chars.map((c, i) => [c, i]));
  }

  get vocabSize(): number {
    return this.idToChar.length;
  }

  encode(text: string): number[] {
    return [...text].map(c => {
      const id = this.charToId.get(c);
      if (id === undefined) throw new Error(`Unknown character: '${c}'`);
      return id;
    });
  }

  decode(ids: number[]): string {
    return ids.map(id => {
      if (id < 0 || id >= this.idToChar.length) {
        throw new Error(`Invalid token ID: ${id}`);
      }
      return this.idToChar[id];
    }).join('');
  }
}
