import { describe, it, expect } from 'vitest';
import { CharTokenizer } from './char-tokenizer.js';

describe('CharTokenizer', () => {
  const corpus = 'hello world';
  const tokenizer = new CharTokenizer(corpus);

  it('has correct vocab size', () => {
    // unique chars in "hello world": ' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w' = 8
    expect(tokenizer.vocabSize).toBe(8);
  });

  it('encode-decode roundtrip', () => {
    const text = 'hello';
    const encoded = tokenizer.encode(text);
    const decoded = tokenizer.decode(encoded);
    expect(decoded).toBe(text);
  });

  it('encode produces integer IDs', () => {
    const ids = tokenizer.encode('hello');
    expect(ids.length).toBe(5);
    ids.forEach(id => {
      expect(Number.isInteger(id)).toBe(true);
      expect(id).toBeGreaterThanOrEqual(0);
      expect(id).toBeLessThan(tokenizer.vocabSize);
    });
  });

  it('throws on unknown character', () => {
    expect(() => tokenizer.encode('xyz')).toThrow();
  });
});
