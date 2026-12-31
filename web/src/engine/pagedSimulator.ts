// Exact TypeScript mirror of kv_lab/paged_kv.py

export interface SimRequest {
  reqId: number;
  promptLen: number;
  reservedMaxLen: number;
  targetOutputLen: number;
  currentLen: number;
  finished: boolean;
  arrivalStep: number;
}

export interface AllocatorMetrics {
  poolTokens: number;
  usedTokens: number;
  reservedTokens: number;
  internalWastedTokens: number;
  externalWastedTokens: number;
  totalWastedTokens: number;
  internalFragPct: number;
  externalFragPct: number;
  wastePct: number;
  activeRequests: number;
  completedRequests: number;
  rejectedRequests: number;
  peakConcurrent: number;
}

export interface ContiguousSegment {
  reqId: number;
  start: number;
  reserved: number;
  used: number;
}

export interface SimulationSnapshot {
  step: number;
  poolTokens: number;
  blockSize: number;
  contiguousSegments: ContiguousSegment[];
  pagedBlockOwners: (number | null)[];
  pagedBlockUsed: number[];
  contiguous: AllocatorMetrics;
  paged: AllocatorMetrics;
}

export const DEFAULT_WORKLOAD: [number, number, number][] = [
  [28, 128, 18],
  [36, 96, 20],
  [44, 144, 24],
  [20, 80, 14],
  [52, 160, 28],
  [24, 96, 12],
  [40, 112, 22],
  [18, 64, 16],
  [32, 128, 26],
  [48, 144, 19],
  [22, 80, 15],
  [38, 112, 21],
];

export class PagedSimulation {
  readonly poolTokens: number;
  readonly blockSize: number;
  readonly numBlocks: number;
  private stepCount = 0;
  private nextReqId = 1;
  private workloadCursor = 0;

  private contigActive: { start: number; reserved: number; req: SimRequest }[] = [];
  private contigCompleted = 0;
  private contigRejected = 0;
  private contigPeak = 0;

  private pagedOwners: (number | null)[] = [];
  private pagedUsed: number[] = [];
  private pagedActive = new Map<number, SimRequest>();
  private pagedCompleted = 0;
  private pagedRejected = 0;
  private pagedPeak = 0;

  constructor(poolTokens = 512, blockSize = 16) {
    this.poolTokens = poolTokens;
    this.blockSize = blockSize;
    this.numBlocks = poolTokens / blockSize;
    this.reset();
  }

  reset(): void {
    this.stepCount = 0;
    this.nextReqId = 1;
    this.workloadCursor = 0;
    this.contigActive = [];
    this.contigCompleted = 0;
    this.contigRejected = 0;
    this.contigPeak = 0;
    this.pagedOwners = new Array(this.numBlocks).fill(null);
    this.pagedUsed = new Array(this.numBlocks).fill(0);
    this.pagedActive = new Map();
    this.pagedCompleted = 0;
    this.pagedRejected = 0;
    this.pagedPeak = 0;
  }

  private targetTotal(req: SimRequest): number {
    return Math.min(req.reservedMaxLen, req.promptLen + req.targetOutputLen);
  }

  private findContiguousHole(size: number): number | null {
    const occupied = this.contigActive
      .map((item) => [item.start, item.start + item.reserved] as [number, number])
      .sort((a, b) => a[0] - b[0]);
    let cursor = 0;
    for (const [s, e] of occupied) {
      if (s - cursor >= size) return cursor;
      cursor = Math.max(cursor, e);
    }
    return this.poolTokens - cursor >= size ? cursor : null;
  }

  private largestContiguousHole(): number {
    const occupied = this.contigActive
      .map((item) => [item.start, item.start + item.reserved] as [number, number])
      .sort((a, b) => a[0] - b[0]);
    let cursor = 0;
    let largest = 0;
    for (const [s, e] of occupied) {
      largest = Math.max(largest, s - cursor);
      cursor = Math.max(cursor, e);
    }
    return Math.max(largest, this.poolTokens - cursor);
  }

  private allocateBlocks(reqId: number, count: number): boolean {
    const free: number[] = [];
    for (let i = 0; i < this.pagedOwners.length; i++) {
      if (this.pagedOwners[i] === null) free.push(i);
    }
    if (free.length < count) return false;
    for (let i = 0; i < count; i++) {
      this.pagedOwners[free[i]] = reqId;
      this.pagedUsed[free[i]] = 0;
    }
    return true;
  }

  private freeRequestBlocks(reqId: number): void {
    for (let i = 0; i < this.pagedOwners.length; i++) {
      if (this.pagedOwners[i] === reqId) {
        this.pagedOwners[i] = null;
        this.pagedUsed[i] = 0;
      }
    }
  }

  private syncPagedFill(req: SimRequest): void {
    let remaining = req.currentLen;
    for (let i = 0; i < this.pagedOwners.length; i++) {
      if (this.pagedOwners[i] === req.reqId) {
        const fill = Math.min(this.blockSize, Math.max(0, remaining));
        this.pagedUsed[i] = fill;
        remaining -= fill;
      }
    }
  }

  addRequest(): SimulationSnapshot {
    const [promptLen, reservedRaw, targetOutputLen] =
      DEFAULT_WORKLOAD[this.workloadCursor % DEFAULT_WORKLOAD.length];
    this.workloadCursor += 1;
    const reservedMaxLen = Math.max(reservedRaw, promptLen);
    const reqId = this.nextReqId++;

    const start = this.findContiguousHole(reservedMaxLen);
    if (start !== null) {
      const req: SimRequest = {
        reqId,
        promptLen,
        reservedMaxLen,
        targetOutputLen,
        currentLen: promptLen,
        finished: false,
        arrivalStep: this.stepCount,
      };
      this.contigActive.push({ start, reserved: reservedMaxLen, req });
      this.contigPeak = Math.max(this.contigPeak, this.contigActive.length);
    } else {
      this.contigRejected += 1;
    }

    const neededBlocks = Math.ceil(promptLen / this.blockSize);
    if (this.allocateBlocks(reqId, neededBlocks)) {
      const req: SimRequest = {
        reqId,
        promptLen,
        reservedMaxLen,
        targetOutputLen,
        currentLen: promptLen,
        finished: false,
        arrivalStep: this.stepCount,
      };
      this.pagedActive.set(reqId, req);
      this.syncPagedFill(req);
      this.pagedPeak = Math.max(this.pagedPeak, this.pagedActive.size);
    } else {
      this.pagedRejected += 1;
    }

    return this.snapshot();
  }

  step(decodeTokens = 8, autoAdmit = true): SimulationSnapshot {
    this.stepCount += 1;

    const nextContig: typeof this.contigActive = [];
    for (const item of this.contigActive) {
      item.req.currentLen = Math.min(this.targetTotal(item.req), item.req.currentLen + decodeTokens);
      if (item.req.currentLen >= this.targetTotal(item.req)) {
        item.req.finished = true;
        this.contigCompleted += 1;
      } else {
        nextContig.push(item);
      }
    }
    this.contigActive = nextContig;

    const finishedIds: number[] = [];
    for (const [reqId, req] of this.pagedActive.entries()) {
      const nextLen = Math.min(this.targetTotal(req), req.currentLen + decodeTokens);
      const curBlocks = this.pagedOwners.filter((o) => o === reqId).length;
      const reqBlocks = Math.ceil(nextLen / this.blockSize);
      if (reqBlocks > curBlocks && !this.allocateBlocks(reqId, reqBlocks - curBlocks)) {
        continue;
      }
      req.currentLen = nextLen;
      this.syncPagedFill(req);
      if (req.currentLen >= this.targetTotal(req)) {
        req.finished = true;
        finishedIds.push(reqId);
      }
    }
    for (const id of finishedIds) {
      this.pagedActive.delete(id);
      this.freeRequestBlocks(id);
      this.pagedCompleted += 1;
    }

    if (autoAdmit) {
      this.addRequest();
    }
    return this.snapshot();
  }

  snapshot(): SimulationSnapshot {
    const cUsed = this.contigActive.reduce((acc, i) => acc + i.req.currentLen, 0);
    const cReserved = this.contigActive.reduce((acc, i) => acc + i.reserved, 0);
    const cInternal = cReserved - cUsed;
    const cFreeTotal = this.poolTokens - cReserved;
    const cLargestHole = this.largestContiguousHole();
    const cExternal = Math.max(0, cFreeTotal - cLargestHole);
    const cTotalWaste = cInternal + cExternal;

    const pUsed = this.pagedUsed.reduce((acc, v) => acc + v, 0);
    const pReserved = this.pagedOwners.filter((o) => o !== null).length * this.blockSize;
    const pInternal = pReserved - pUsed;

    return {
      step: this.stepCount,
      poolTokens: this.poolTokens,
      blockSize: this.blockSize,
      contiguousSegments: this.contigActive
        .map((i) => ({
          reqId: i.req.reqId,
          start: i.start,
          reserved: i.reserved,
          used: i.req.currentLen,
        }))
        .sort((a, b) => a.start - b.start),
      pagedBlockOwners: [...this.pagedOwners],
      pagedBlockUsed: [...this.pagedUsed],
      contiguous: {
        poolTokens: this.poolTokens,
        usedTokens: cUsed,
        reservedTokens: cReserved,
        internalWastedTokens: cInternal,
        externalWastedTokens: cExternal,
        totalWastedTokens: cTotalWaste,
        internalFragPct: cReserved > 0 ? (cInternal / cReserved) * 100 : 0,
        externalFragPct: (cExternal / this.poolTokens) * 100,
        wastePct: (cTotalWaste / this.poolTokens) * 100,
        activeRequests: this.contigActive.length,
        completedRequests: this.contigCompleted,
        rejectedRequests: this.contigRejected,
        peakConcurrent: this.contigPeak,
      },
      paged: {
        poolTokens: this.poolTokens,
        usedTokens: pUsed,
        reservedTokens: pReserved,
        internalWastedTokens: pInternal,
        externalWastedTokens: 0,
        totalWastedTokens: pInternal,
        internalFragPct: pReserved > 0 ? (pInternal / pReserved) * 100 : 0,
        externalFragPct: 0,
        wastePct: (pInternal / this.poolTokens) * 100,
        activeRequests: this.pagedActive.size,
        completedRequests: this.pagedCompleted,
        rejectedRequests: this.pagedRejected,
        peakConcurrent: this.pagedPeak,
      },
    };
  }
}
