import { levelOf, type GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import { valueOf } from "./common";
import {
  num,
  type Observation,
  type Optimizer,
  type OptimizerContext,
  type OptimizerFactory,
  type OptimizerParams,
} from "./types";

interface Node {
  readonly depth: number;
  /** Feasible leaves (lattice points) below this node. */
  readonly total: number;
  evaluated: number;
  visits: number;
  sum: number;
  best: number;
  children: Map<number, Node>;
  /** Child keys not yet expanded (shuffled). */
  untried: number[];
}

interface TrieNode {
  /** Feasible leaves below this node. */
  count: number;
  readonly children: Map<number, TrieNode>;
}

/** Trie keys of a lattice point: (level,) k_Li, k_P, lattice index. */
function trieKeys(domain: SearchDomain, p: GridPoint): number[] {
  const keys = [p[0], p[1], domain.indexOf(p)];
  return domain.temperature ? [levelOf(p), ...keys] : keys;
}

/**
 * Feasible-prefix trie of the lattice in canonical order (temperature level
 * for thermal domains, then k_Li, k_P, k_Ge; k_S is implied). Built from the
 * domain's own enumeration, so every prefix it offers has a feasible
 * completion (constraint-aware prefix pruning for the charge-neutral section
 * and element bounds).
 */
class PrefixTrie {
  readonly root: TrieNode = { count: 0, children: new Map() };
  readonly depth: number;
  constructor(domain: SearchDomain) {
    this.depth = domain.temperature ? 4 : 3;
    for (let i = 0; i < domain.size; i++) {
      let node = this.root;
      node.count++;
      for (const k of trieKeys(domain, domain.pointAt(i))) {
        let ch = node.children.get(k);
        if (!ch) node.children.set(k, (ch = { count: 0, children: new Map() }));
        ch.count++;
        node = ch;
      }
    }
  }
  /** Child keys and leaf counts of the node at `path`. */
  children(path: readonly number[]): { keys: number[]; counts: number[] } {
    let node = this.root;
    for (const k of path) node = node.children.get(k)!;
    const keys = [...node.children.keys()];
    return { keys, counts: keys.map((k) => node.children.get(k)!.count) };
  }
}

/**
 * Monte Carlo tree search that builds a composition element by element in
 * canonical order (temperature level first for thermal domains, then k_Li,
 * k_P, k_Ge; k_S follows). Selection uses UCT
 * on the best (default) or mean observed value below each node, normalised to
 * the running [min, max] range, with
 * progressive widening (a node may expand ceil(pw * visits^alpha) children)
 * because the root alone has ~N children. A new child is completed by a
 * uniform random rollout to an unevaluated leaf; the leaf's observation is
 * backed up along the full path. Fully evaluated subtrees are pruned in
 * noise-free runs; the shared initial design is backed up into the tree first.
 */
class TreeSearch implements Optimizer {
  private domain!: SearchDomain;
  private rng!: Rng;
  private trie!: PrefixTrie;
  private root!: Node;
  private noisy = false;
  private lo = Infinity;
  private hi = -Infinity;
  private path: Node[] = [];
  private readonly c: number;
  private readonly pw: number;
  private readonly alpha: number;
  private readonly maxBackup: boolean;
  private stats = { nodes: 0, rollouts: 0, prunedLeaves: 0 };

  constructor(params: OptimizerParams) {
    this.c = num(params, "c", 0.5);
    this.pw = num(params, "pw", 1.5);
    this.alpha = num(params, "alpha", 0.5);
    this.maxBackup = params.maxBackup !== false;
  }

  initialize(
    domain: SearchDomain,
    initial: readonly Observation[],
    rng: Rng,
    ctx: OptimizerContext,
  ): void {
    this.domain = domain;
    this.rng = rng;
    this.noisy = ctx.noisy;
    this.trie = new PrefixTrie(domain);
    this.root = this.makeNode([], domain.size);
    for (const o of initial) {
      this.path = this.pathTo(o.point);
      this.backup(valueOf(o));
    }
  }

  private makeNode(path: readonly number[], total: number): Node {
    this.stats.nodes++;
    const untried = path.length < this.trie.depth ? [...this.trie.children(path).keys] : [];
    for (let i = untried.length - 1; i > 0; i--) {
      const j = this.rng.int(i + 1);
      [untried[i], untried[j]] = [untried[j]!, untried[i]!];
    }
    return {
      depth: path.length,
      total,
      evaluated: 0,
      visits: 0,
      sum: 0,
      best: -Infinity,
      children: new Map(),
      untried,
    };
  }

  private keysOf(p: GridPoint): number[] {
    return trieKeys(this.domain, p);
  }

  private child(node: Node, prefix: readonly number[], key: number): Node {
    let ch = node.children.get(key);
    if (!ch) {
      const { keys, counts } = this.trie.children(prefix);
      const total = counts[keys.indexOf(key)] ?? 1;
      ch = this.makeNode([...prefix, key], total);
      node.children.set(key, ch);
      const u = node.untried.indexOf(key);
      if (u >= 0) node.untried.splice(u, 1);
    }
    return ch;
  }

  private pathTo(p: GridPoint): Node[] {
    const keys = this.keysOf(p);
    const out = [this.root];
    let node = this.root;
    for (let d = 0; d < this.trie.depth; d++) {
      node = this.child(node, keys.slice(0, d), keys[d]!);
      out.push(node);
    }
    return out;
  }

  private open(n: Node): boolean {
    return this.noisy || n.evaluated < n.total;
  }

  private score(n: Node, parentVisits: number): number {
    const range = this.hi - this.lo;
    const mean = n.visits > 0 ? (this.maxBackup ? n.best : n.sum / n.visits) : this.lo;
    const exploit = range > 0 ? (mean - this.lo) / range : 0.5;
    return exploit + this.c * Math.sqrt(Math.log(parentVisits + 1) / (n.visits + 1e-9));
  }

  /** Uniform random unevaluated leaf below a freshly expanded node. */
  private rollout(prefix: number[], node: Node): number {
    this.stats.rollouts++;
    let cur = prefix;
    let n: Node | undefined = node;
    while (cur.length < this.trie.depth) {
      const { keys, counts } = this.trie.children(cur);
      // Weight each child by its number of unevaluated leaves.
      const w = keys.map((k, i) => {
        const ch = n?.children.get(k);
        return ch
          ? this.open(ch)
            ? this.noisy
              ? ch.total
              : ch.total - ch.evaluated
            : 0
          : counts[i]!;
      });
      let r = this.rng.next() * w.reduce((a, b) => a + b, 0);
      let pick = keys.length - 1;
      for (let i = 0; i < keys.length; i++) {
        r -= w[i]!;
        if (r < 0 && w[i]! > 0) {
          pick = i;
          break;
        }
      }
      n = n?.children.get(keys[pick]!);
      cur = [...cur, keys[pick]!];
    }
    return cur[cur.length - 1]!;
  }

  ask(): GridPoint {
    let node = this.root;
    const prefix: number[] = [];
    while (node.depth < this.trie.depth) {
      const limit = Math.max(1, Math.ceil(this.pw * Math.pow(node.visits + 1, this.alpha)));
      const expanded = [...node.children.entries()].filter(([, ch]) => this.open(ch));
      if (node.untried.length > 0 && (expanded.length < limit || expanded.length === 0)) {
        const key = node.untried[node.untried.length - 1]!;
        const ch = this.child(node, prefix, key);
        prefix.push(key);
        const leaf = prefix.length === this.trie.depth ? key : this.rollout([...prefix], ch);
        return this.domain.pointAt(leaf);
      }
      let best: [number, Node] | null = null;
      let bestScore = -Infinity;
      for (const e of expanded) {
        const s = this.score(e[1], node.visits);
        if (s > bestScore) {
          bestScore = s;
          best = e;
        }
      }
      if (!best) break;
      prefix.push(best[0]);
      node = best[1];
    }
    // Exhausted tree (cannot happen while unevaluated points remain): any point.
    return this.domain.sample(this.rng);
  }

  private backup(value: number): void {
    if (Number.isFinite(value)) {
      this.lo = Math.min(this.lo, value);
      this.hi = Math.max(this.hi, value);
    }
    const v = Number.isFinite(value) ? value : this.lo;
    const leaf = this.path[this.path.length - 1]!;
    const fresh = leaf.evaluated === 0;
    for (const n of this.path) {
      n.visits++;
      if (Number.isFinite(v)) n.sum += v;
      n.best = Math.max(n.best, value);
      if (fresh) n.evaluated++;
    }
    if (fresh) this.stats.prunedLeaves++;
  }

  tell(o: Observation): void {
    this.path = this.pathTo(o.point);
    this.backup(valueOf(o));
  }

  diagnostics() {
    return { ...this.stats };
  }
}

export const mctsFactory: OptimizerFactory = {
  id: "mcts",
  label: "Monte Carlo tree search",
  short: "MCTS",
  version: "1.0.0",
  priority: "P1",
  description:
    "UCT over canonical element counts (Li → P → Ge, S implied) on a feasible-prefix trie, progressive widening, random rollouts to unevaluated leaves.",
  defaults: { c: 0.5, pw: 1.5, alpha: 0.5, maxBackup: true },
  paramSpecs: [
    { key: "c", label: "UCT c", kind: "number", min: 0, max: 5, step: 0.05 },
    { key: "pw", label: "Widening k", kind: "number", min: 0.1, max: 10, step: 0.1 },
    { key: "alpha", label: "Widening α", kind: "number", min: 0, max: 1, step: 0.05 },
    { key: "maxBackup", label: "Max backup (else mean)", kind: "boolean" },
  ],
  create: (params) => new TreeSearch(params),
};
