// Tokenizer interface - common contract for all tokenizer implementations
export interface Tokenizer {
  vocabSize: number;
  encode(text: string): number[];
  decode(ids: number[]): string;
}
