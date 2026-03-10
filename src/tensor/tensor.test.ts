import { describe, it, expect } from 'vitest';
import { Tensor } from './tensor.js';

describe('Tensor', () => {
  describe('construction', () => {
    it('creates zeros tensor', () => {
      const t = Tensor.zeros([2, 3]);
      expect(t.shape).toEqual([2, 3]);
      expect(t.size).toBe(6);
      expect(Array.from(t.data)).toEqual([0, 0, 0, 0, 0, 0]);
    });

    it('creates from nested array', () => {
      const t = Tensor.from([[1, 2, 3], [4, 5, 6]]);
      expect(t.shape).toEqual([2, 3]);
      expect(t.get(1, 2)).toBe(6);
    });

    it('creates randn with correct shape', () => {
      const t = Tensor.randn([100]);
      expect(t.shape).toEqual([100]);
      // Mean should be roughly 0 for large samples
      const mean = Array.from(t.data).reduce((a, b) => a + b) / t.size;
      expect(Math.abs(mean)).toBeLessThan(0.5);
    });
  });

  describe('element-wise operations', () => {
    it('adds two tensors', () => {
      const a = Tensor.from([1, 2, 3]);
      const b = Tensor.from([4, 5, 6]);
      const c = a.add(b);
      expect(Array.from(c.data)).toEqual([5, 7, 9]);
    });

    it('multiplies element-wise', () => {
      const a = Tensor.from([2, 3]);
      const b = Tensor.from([4, 5]);
      const c = a.mul(b);
      expect(Array.from(c.data)).toEqual([8, 15]);
    });

    it('scales by scalar', () => {
      const a = Tensor.from([1, 2, 3]);
      const b = a.scale(2);
      expect(Array.from(b.data)).toEqual([2, 4, 6]);
    });
  });

  describe('matmul', () => {
    it('2D matrix multiply', () => {
      const a = Tensor.from([[1, 2], [3, 4]]); // 2x2
      const b = Tensor.from([[5, 6], [7, 8]]); // 2x2
      const c = a.matmul(b);
      expect(c.shape).toEqual([2, 2]);
      // [1*5+2*7, 1*6+2*8] = [19, 22]
      // [3*5+4*7, 3*6+4*8] = [43, 50]
      expect(c.get(0, 0)).toBe(19);
      expect(c.get(0, 1)).toBe(22);
      expect(c.get(1, 0)).toBe(43);
      expect(c.get(1, 1)).toBe(50);
    });

    it('2x3 * 3x2 matmul', () => {
      const a = Tensor.from([[1, 2, 3], [4, 5, 6]]); // 2x3
      const b = Tensor.from([[7, 8], [9, 10], [11, 12]]); // 3x2
      const c = a.matmul(b);
      expect(c.shape).toEqual([2, 2]);
      expect(c.get(0, 0)).toBe(1*7 + 2*9 + 3*11); // 58
      expect(c.get(0, 1)).toBe(1*8 + 2*10 + 3*12); // 64
    });

    it('3D batched matmul', () => {
      // Batch of 2, each 2x2 matrix
      const aData = new Float32Array([1,0,0,1, 2,0,0,2]); // identity, 2*identity
      const bData = new Float32Array([3,4,5,6, 3,4,5,6]);
      const a = new Tensor(aData, [2, 2, 2]);
      const b = new Tensor(bData, [2, 2, 2]);
      const c = a.matmul(b);
      expect(c.shape).toEqual([2, 2, 2]);
      // Batch 0: identity * [[3,4],[5,6]] = [[3,4],[5,6]]
      expect(c.get(0, 0, 0)).toBe(3);
      // Batch 1: 2I * [[3,4],[5,6]] = [[6,8],[10,12]]
      expect(c.get(1, 0, 0)).toBe(6);
      expect(c.get(1, 1, 1)).toBe(12);
    });
  });

  describe('transpose', () => {
    it('transposes 2D tensor', () => {
      const a = Tensor.from([[1, 2, 3], [4, 5, 6]]); // 2x3
      const b = a.transpose();
      expect(b.shape).toEqual([3, 2]);
      expect(b.get(0, 0)).toBe(1);
      expect(b.get(0, 1)).toBe(4);
      expect(b.get(2, 0)).toBe(3);
      expect(b.get(2, 1)).toBe(6);
    });

    it('double transpose returns original', () => {
      const a = Tensor.from([[1, 2], [3, 4]]);
      const b = a.transpose().transpose();
      expect(Array.from(b.data)).toEqual(Array.from(a.data));
    });
  });

  describe('softmax', () => {
    it('sums to 1', () => {
      const a = Tensor.from([1, 2, 3, 4]);
      const s = a.softmax();
      const sum = Array.from(s.data).reduce((a, b) => a + b);
      expect(sum).toBeCloseTo(1, 5);
    });

    it('values are in [0, 1]', () => {
      const a = Tensor.from([1, 2, 3]);
      const s = a.softmax();
      for (const v of s.data) {
        expect(v).toBeGreaterThanOrEqual(0);
        expect(v).toBeLessThanOrEqual(1);
      }
    });

    it('2D softmax along last dim', () => {
      const a = Tensor.from([[1, 2], [3, 4]]);
      const s = a.softmax();
      // Each row should sum to 1
      expect(s.get(0, 0) + s.get(0, 1)).toBeCloseTo(1, 5);
      expect(s.get(1, 0) + s.get(1, 1)).toBeCloseTo(1, 5);
    });
  });

  describe('reductions', () => {
    it('sum all elements', () => {
      const a = Tensor.from([1, 2, 3]);
      expect(a.sum().data[0]).toBe(6);
    });

    it('sum along axis', () => {
      const a = Tensor.from([[1, 2], [3, 4]]);
      const s = a.sum(0); // sum along rows -> [4, 6]
      expect(Array.from(s.data)).toEqual([4, 6]);
    });

    it('max along axis', () => {
      const a = Tensor.from([[1, 5], [3, 2]]);
      const m = a.max(0); // max along rows -> [3, 5]
      expect(Array.from(m.data)).toEqual([3, 5]);
    });

    it('mean', () => {
      const a = Tensor.from([2, 4, 6]);
      expect(a.mean().data[0]).toBeCloseTo(4);
    });
  });

  describe('reshape and slice', () => {
    it('reshapes tensor', () => {
      const a = Tensor.from([1, 2, 3, 4, 5, 6]);
      const b = a.reshape([2, 3]);
      expect(b.shape).toEqual([2, 3]);
      expect(b.get(1, 0)).toBe(4);
    });

    it('slices along dimension', () => {
      const a = Tensor.from([[1, 2, 3], [4, 5, 6]]);
      const b = a.slice(1, 0, 2); // first 2 columns
      expect(b.shape).toEqual([2, 2]);
      expect(b.get(0, 0)).toBe(1);
      expect(b.get(0, 1)).toBe(2);
      expect(b.get(1, 0)).toBe(4);
    });
  });
});
