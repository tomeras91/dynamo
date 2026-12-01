// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// SPDX-FileCopyrightText: Copyright (c) 2024 Simo Lin, Chang Su, Keyang Ru (llm-tokenizer authors)
//
// Portions adapted from sgl-project/llm-tokenizer v1.3.2 (Apache-2.0).
// Upstream: https://github.com/lightseekorg/smg
// Modifications: removed `add_special_tokens` plumbing (Dynamo's Encoder has no such
// flag), bound `insert_at_boundaries` on `Encoder` rather than `Tokenizer`, retargeted
// imports onto `crate::traits`.

//! L1 Cache: Special-token boundary prefix cache
//!
//! Caches tokenization results at special token boundaries.
//! Special tokens (like `<|im_start|>`, `<|im_end|>`) are atomic in BPE tokenizers
//! (`special: true, normalized: false`), making them the ONLY safe split points that
//! guarantee correctness: `tokenize(prefix) + tokenize(suffix) == tokenize(prefix + suffix)`.
//!
//! No fallback to whitespace/punctuation — better to not cache than risk corruption.
//!
//! # Storage: a prefix tree of token deltas
//!
//! Every cached boundary is a [`PrefixNode`]: the tokens of the text between its parent
//! boundary and itself (the *delta*), plus a shared pointer to the parent node. A boundary's
//! cumulative tokens are the concatenation of the deltas on its path to the root. So caching
//! every boundary of a prompt costs O(prompt) token bytes, not O(boundaries x prompt), and a
//! request can afford to cache **every** boundary it tokenizes: on a full miss all of them, on
//! a partial hit all of those deeper than the match. The next request of a growing
//! conversation then hits at the deepest boundary it shares with this one, even when the
//! client rewrote the last message (agentic replays, edited turns, templates that re-render
//! the final message): only the text after that shared boundary is tokenized again.
//!
//! Storage and eviction are delegated to a weighted [`moka`] `sync::Cache`: entries are keyed
//! by the blake3 digest of a namespace and `input[0..boundary]` and weighed by their delta's
//! token bytes. A node keeps its ancestors alive through the parent pointers even after moka
//! evicts them, so resident memory can exceed the budget by the ancestry of live entries; a hit
//! re-touches the whole ancestor chain so that, under LRU, a live conversation's path stays
//! resident and counted. The eviction policy is LRU or moka's TinyLFU
//! ([`SharedTokenizerCache::with_policy`]).

use std::{
    hash::BuildHasherDefault,
    mem::size_of_val,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use aho_corasick::AhoCorasick;
use moka::{policy::EvictionPolicy, sync::Cache};
use rustc_hash::FxHasher;

use crate::{TokenIdType, traits::Encoder};

/// Hash type for cache keys
type Blake3Hash = [u8; 32];

/// First byte hashed for a segment key (see [`L1Cache::segment_key`]).
const SEGMENT_KEY_TAG: u8 = 0xFF;

/// Most boundaries one encode inserts. A prompt with more new boundaries than this caches
/// only its deepest ones (the first kept node's delta then spans the skipped segments, which
/// is exact by the same split invariant); this bounds per-request inserts for prompts that
/// contain huge numbers of special tokens.
const MAX_NEW_NODES_PER_ENCODE: usize = 4096;

/// Keys are blake3 digests (already uniformly distributed), so a fast non-DoS-resistant
/// hasher suffices — no need for the default SipHash.
type PrefixHasher = BuildHasherDefault<FxHasher>;

/// Weighted cache mapping a prefix's blake3 digest to its node in the prefix tree.
type PrefixCache = Cache<Blake3Hash, CachedPrefix, PrefixHasher>;

/// One cached boundary: the tokens since the parent boundary, and the parent.
pub(super) struct PrefixNode {
    parent: Option<Arc<PrefixNode>>,
    /// This node's own cache key (re-touched when a descendant hits).
    key: Blake3Hash,
    delta: Box<[TokenIdType]>,
    /// Cumulative token count from the root through this node.
    len: usize,
}

impl PrefixNode {
    fn new(parent: Option<Arc<PrefixNode>>, key: Blake3Hash, delta: &[TokenIdType]) -> Self {
        let len = parent.as_ref().map_or(0, |p| p.len) + delta.len();
        Self {
            parent,
            key,
            delta: delta.into(),
            len,
        }
    }

    /// Cumulative tokens from the root through this node.
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Append this node's cumulative tokens to `out`.
    pub(super) fn extend_into(&self, out: &mut Vec<TokenIdType>) {
        let mut chain: Vec<&PrefixNode> = Vec::new();
        let mut cur = Some(self);
        while let Some(node) = cur {
            chain.push(node);
            cur = node.parent.as_deref();
        }
        out.reserve(self.len);
        for node in chain.iter().rev() {
            out.extend_from_slice(&node.delta);
        }
    }

    /// This node's cumulative tokens as a new vector with room for `extra` more.
    pub(super) fn to_vec_with_capacity(&self, extra: usize) -> Vec<TokenIdType> {
        let mut out = Vec::with_capacity(self.len + extra);
        self.extend_into(&mut out);
        out
    }

    pub(super) fn tokens(&self) -> Arc<[TokenIdType]> {
        self.to_vec_with_capacity(0).into()
    }
}

impl Drop for PrefixNode {
    /// Unlink the parent chain iteratively: a long chain dropped recursively could overflow
    /// the stack.
    fn drop(&mut self) {
        let mut parent = self.parent.take();
        while let Some(node) = parent {
            match Arc::try_unwrap(node) {
                Ok(mut node) => parent = node.parent.take(),
                Err(_) => break,
            }
        }
    }
}

#[derive(Clone)]
struct CachedPrefix {
    namespace: Blake3Hash,
    node: Arc<PrefixNode>,
}

impl CachedPrefix {
    fn weight(&self) -> u32 {
        size_of_val(self.node.delta.as_ref()).clamp(1, u32::MAX as usize) as u32
    }

    #[cfg(test)]
    fn tokens(&self) -> Arc<[TokenIdType]> {
        self.node.tokens()
    }
}

/// Eviction policy of a [`SharedTokenizerCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TokenizerCachePolicy {
    /// moka's default: TinyLFU admission with LRU eviction. A full cache admits a new entry
    /// only if its estimated access frequency beats the victims'.
    #[default]
    TinyLfu,
    /// Plain LRU: always admit, evict the least recently used. Suits conversation prefixes,
    /// which are new keys on every turn and are re-used by the conversation's next turn.
    Lru,
}

/// Shared storage and eviction budget for any number of cached tokenizers.
///
/// Clones share the same entries and capacity. The budget counts token-ID payloads,
/// excluding keys, metadata, and tokenizer objects. Moka enforces it on a best-effort
/// basis through deferred maintenance; it is not a process-memory limit.
#[derive(Clone)]
pub struct SharedTokenizerCache {
    cache: PrefixCache,
}

/// Storage statistics after pending maintenance. Concurrent writes can change them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedTokenizerCacheStats {
    pub entries: usize,
    pub memory_bytes: usize,
}

impl SharedTokenizerCache {
    /// A cache with moka's default TinyLFU policy.
    pub fn new(max_memory_bytes: usize) -> Self {
        Self::with_policy(max_memory_bytes, TokenizerCachePolicy::TinyLfu)
    }

    pub fn with_policy(max_memory_bytes: usize, policy: TokenizerCachePolicy) -> Self {
        let eviction = match policy {
            TokenizerCachePolicy::TinyLfu => EvictionPolicy::tiny_lfu(),
            TokenizerCachePolicy::Lru => EvictionPolicy::lru(),
        };
        Self {
            cache: Cache::builder()
                .max_capacity(max_memory_bytes as u64)
                .eviction_policy(eviction)
                .weigher(|_key: &Blake3Hash, entry: &CachedPrefix| entry.weight())
                .build_with_hasher(PrefixHasher::default()),
        }
    }

    /// Combined token-ID byte budget for all namespaces.
    pub fn max_memory_bytes(&self) -> usize {
        self.cache.policy().max_capacity().expect("capacity is set") as usize
    }

    /// Combined storage usage for all namespaces.
    pub fn stats(&self) -> SharedTokenizerCacheStats {
        self.cache.run_pending_tasks();
        SharedTokenizerCacheStats {
            entries: self.cache.entry_count() as usize,
            memory_bytes: self.cache.weighted_size() as usize,
        }
    }

    fn namespace_stats(&self, namespace: &Blake3Hash) -> SharedTokenizerCacheStats {
        self.cache.run_pending_tasks();
        let mut stats = SharedTokenizerCacheStats::default();
        for (_, entry) in &self.cache {
            if &entry.namespace == namespace {
                stats.entries += 1;
                stats.memory_bytes += entry.weight() as usize;
            }
        }
        stats
    }
}

fn namespace_hasher(namespace: &[u8]) -> blake3::Hasher {
    let mut hasher = blake3::Hasher::new();
    // Frame the namespace so its end cannot be confused with the prefix's start.
    hasher.update(&(namespace.len() as u64).to_le_bytes());
    hasher.update(namespace);
    hasher
}

/// Request-local lookup result: the matched node and the input's boundaries deeper than it.
pub(super) struct PrefixMatch {
    node: Arc<PrefixNode>,
    pub(super) prefix_len: usize,
    deepest_boundary: usize,
    /// Boundaries deeper than `prefix_len`, ascending, with their digests; `None` when the
    /// match came from the public compatibility API without retained hashes.
    deeper: Option<Vec<(usize, Blake3Hash)>>,
}

impl PrefixMatch {
    /// Cumulative tokens of the matched prefix.
    pub(super) fn cached_len(&self) -> usize {
        self.node.len()
    }
}

/// A miss retains lookup's boundary hashes for population without another input scan.
pub(super) enum PrefixLookup {
    Hit(PrefixMatch),
    Miss(Vec<(usize, Blake3Hash)>),
}

/// Hash sorted boundary prefixes incrementally.
fn hash_prefixes<'a>(
    mut hasher: blake3::Hasher,
    input: &'a str,
    boundaries: &'a [usize],
) -> impl Iterator<Item = (usize, Blake3Hash)> + 'a {
    let mut last_pos = 0;
    boundaries.iter().map(move |&boundary_pos| {
        hasher.update(&input.as_bytes()[last_pos..boundary_pos]);
        last_pos = boundary_pos;
        (boundary_pos, *hasher.finalize().as_bytes())
    })
}

/// Positions immediately after each special-token occurrence in `text`.
///
/// Callers supply token strings that the inner tokenizer treats as atomic, so a boundary
/// immediately after a selected occurrence is a safe split point:
/// `tokenize(prefix) + tokenize(suffix) == tokenize(prefix + suffix)`. The overlapping scan
/// is safe only when registered special-token occurrences cannot overlap; construction
/// screens out other sets with [`first_unsafe_overlap`]. A boundary at the end of the input
/// is omitted because there is no suffix to encode.
fn boundaries_with(text: &str, matcher: &AhoCorasick) -> Vec<usize> {
    let mut boundaries: Vec<usize> = matcher
        .find_overlapping_iter(text)
        .map(|m| m.end())
        .filter(|&end| end < text.len())
        .collect();
    boundaries.sort_unstable();
    boundaries.dedup();
    boundaries
}

fn has_nontrivial_self_overlap(token: &str) -> bool {
    let bytes = token.as_bytes();
    (1..bytes.len()).any(|overlap| bytes[bytes.len() - overlap..] == bytes[..overlap])
}

fn tokens_can_overlap(a: &str, b: &str) -> bool {
    if a.contains(b) || b.contains(a) {
        return true;
    }

    let a = a.as_bytes();
    let b = b.as_bytes();
    let max_overlap = a.len().min(b.len());
    (1..max_overlap).any(|overlap| {
        a[a.len() - overlap..] == b[..overlap] || b[b.len() - overlap..] == a[..overlap]
    })
}

/// Returns the first pair of special tokens whose occurrences can overlap.
///
/// [`boundaries_with`] reports the end of *every* occurrence of *every* special token.
/// That equals the tokenizer's own segmentation only when occurrences cannot overlap;
/// otherwise a reported boundary can land strictly inside the span the tokenizer actually
/// consumed, and splitting there breaks the module invariant
/// `tokenize(prefix) + tokenize(suffix) == tokenize(prefix + suffix)`.
pub(super) fn first_unsafe_overlap(special_tokens: &[String]) -> Option<(&str, &str)> {
    for (index, token) in special_tokens.iter().enumerate() {
        if token.is_empty() {
            continue;
        }
        if has_nontrivial_self_overlap(token) {
            return Some((token, token));
        }
        for other in &special_tokens[index + 1..] {
            if !other.is_empty() && token != other && tokens_can_overlap(token, other) {
                return Some((token, other));
            }
        }
    }

    None
}

/// Test-only reference: build a one-off automaton and find boundaries. Production goes
/// through [`L1Cache::boundaries`], which reuses a process-once automaton.
#[cfg(test)]
fn find_special_token_boundaries(text: &str, special_tokens: &[&str]) -> Vec<usize> {
    if special_tokens.is_empty() {
        return Vec::new();
    }
    let matcher = AhoCorasick::new(special_tokens)
        .expect("special tokens form a valid Aho-Corasick automaton");
    boundaries_with(text, &matcher)
}

/// Optional per-event observer. `on_hit` runs after each cache hit, `on_miss`
/// after each miss — wired by `CachedTokenizer::with_observer` to push events
/// straight into Prometheus counters without a periodic sampling step.
pub type CacheEventFn = Arc<dyn Fn() + Send + Sync>;

/// L1 cache: prefix matching at special-token boundaries, backed by a weighted
/// [`moka`] cache that owns storage, recency/frequency tracking, and eviction. Hit/miss
/// counts (our notion of a *prefix* hit) are tracked separately for metrics.
pub struct L1Cache {
    cache: SharedTokenizerCache,
    shared: bool,
    namespace: Vec<u8>,
    namespace_hash: Blake3Hash,
    /// Aho-Corasick automaton over the special tokens, built once at construction (`None`
    /// when there are no special tokens). Lets boundary detection be a single pass.
    matcher: Option<AhoCorasick>,
    hits: AtomicU64,
    misses: AtomicU64,
    on_hit: Option<CacheEventFn>,
    on_miss: Option<CacheEventFn>,
}

impl L1Cache {
    /// `special_tokens` is the atomic special-token set whose boundaries the cache splits
    /// at; an empty set leaves L1 inert (no boundaries, no entries).
    pub fn new(max_memory: usize, special_tokens: Vec<String>) -> Self {
        Self {
            shared: false,
            ..Self::new_with_cache(SharedTokenizerCache::new(max_memory), special_tokens, b"")
        }
    }

    /// Use shared storage. Equal namespaces must describe identical tokenizer behavior.
    pub fn new_with_cache(
        cache: SharedTokenizerCache,
        mut special_tokens: Vec<String>,
        namespace: &[u8],
    ) -> Self {
        special_tokens.retain(|token| !token.is_empty());

        // Build the boundary automaton once; `None` when there are no special tokens.
        let matcher = (!special_tokens.is_empty()).then(|| {
            AhoCorasick::new(&special_tokens)
                .expect("special tokens form a valid Aho-Corasick automaton")
        });

        Self {
            cache,
            shared: true,
            namespace: namespace.to_vec(),
            namespace_hash: *namespace_hasher(namespace).finalize().as_bytes(),
            matcher,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            on_hit: None,
            on_miss: None,
        }
    }

    fn hasher(&self) -> blake3::Hasher {
        namespace_hasher(&self.namespace)
    }

    fn hash_prefix(&self, prefix: &[u8]) -> Blake3Hash {
        let mut hasher = self.hasher();
        hasher.update(prefix);
        *hasher.finalize().as_bytes()
    }

    fn insert_node(&self, hash: Blake3Hash, node: Arc<PrefixNode>) {
        self.cache.cache.insert(
            hash,
            CachedPrefix {
                namespace: self.namespace_hash,
                node,
            },
        );
    }

    /// Insert a root entry holding `tokens` (used by the per-segment cache).
    pub(super) fn insert(&self, hash: Blake3Hash, tokens: Arc<[TokenIdType]>) {
        self.insert_node(hash, Arc::new(PrefixNode::new(None, hash, &tokens)));
    }

    /// Key of one renderer segment's tokens.
    ///
    /// Prefix keys hash UTF-8 text, which never contains the byte `0xFF`; starting the
    /// segment key with it keeps the two key spaces disjoint within a namespace.
    pub(super) fn segment_key(&self, text: &str, allow_special: bool) -> Blake3Hash {
        let mut hasher = self.hasher();
        hasher.update(&[SEGMENT_KEY_TAG, allow_special as u8]);
        hasher.update(text.as_bytes());
        *hasher.finalize().as_bytes()
    }

    /// Cumulative tokens of an entry.
    pub(super) fn get(&self, key: &Blake3Hash) -> Option<Arc<[TokenIdType]>> {
        self.cache.cache.get(key).map(|entry| entry.node.tokens())
    }

    /// Count one lookup in the hit / miss counters and notify the observers.
    pub(super) fn record_lookup(&self, hit: bool) {
        if hit {
            self.hits.fetch_add(1, Ordering::Relaxed);
            if let Some(cb) = &self.on_hit {
                cb();
            }
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            if let Some(cb) = &self.on_miss {
                cb();
            }
        }
    }

    /// Install hit/miss callbacks. Replaces any previously-set observers.
    pub fn set_observer(&mut self, on_hit: CacheEventFn, on_miss: CacheEventFn) {
        self.on_hit = Some(on_hit);
        self.on_miss = Some(on_miss);
    }

    /// Special-token boundaries in `text` via the process-once Aho-Corasick automaton built
    /// at construction — a single pass over the input rather than one `str::find` sweep per
    /// token. Empty when the cache has no special tokens.
    fn boundaries(&self, text: &str) -> Vec<usize> {
        match &self.matcher {
            Some(matcher) => boundaries_with(text, matcher),
            None => Vec::new(),
        }
    }

    /// Refresh the recency of every ancestor of a hit node still in the cache, so that a
    /// conversation in use keeps its whole path resident (and counted against the budget).
    fn touch_ancestors(&self, node: &PrefixNode) {
        let mut cur = node.parent.as_deref();
        while let Some(ancestor) = cur {
            let _ = self.cache.cache.get(&ancestor.key);
            cur = ancestor.parent.as_deref();
        }
    }

    /// Try to find the longest prefix match at a special-token boundary.
    ///
    /// Returns `(cached_tokens, byte_offset, deepest_boundary)` if found. The caller
    /// extends the cached tokens with a fresh encode of `input[byte_offset..]`;
    /// `deepest_boundary` is the deepest special-token boundary in `input` (end-exclusive).
    pub fn longest_prefix_match(&self, input: &str) -> Option<(Arc<[TokenIdType]>, usize, usize)> {
        match self.lookup_prefix(input) {
            PrefixLookup::Hit(matched) => Some((
                matched.node.tokens(),
                matched.prefix_len,
                matched.deepest_boundary,
            )),
            PrefixLookup::Miss(_) => None,
        }
    }

    /// Look up the longest cached prefix, retaining hashes for extension or population.
    /// The returned offsets and digests must be used with this same input.
    pub(super) fn lookup_prefix(&self, input: &str) -> PrefixLookup {
        let boundaries = self.boundaries(input);

        if boundaries.is_empty() {
            self.record_lookup(false);
            return PrefixLookup::Miss(Vec::new());
        }

        let mut prefix_hashes: Vec<_> = hash_prefixes(self.hasher(), input, &boundaries).collect();

        for index in (0..prefix_hashes.len()).rev() {
            let (boundary_pos, hash_bytes) = prefix_hashes[index];
            if let Some(entry) = self.cache.cache.get(&hash_bytes) {
                self.record_lookup(true);
                self.touch_ancestors(&entry.node);
                let deepest_boundary = prefix_hashes.last().expect("non-empty").0;
                let deeper = prefix_hashes.split_off(index + 1);
                return PrefixLookup::Hit(PrefixMatch {
                    node: entry.node,
                    prefix_len: boundary_pos,
                    deepest_boundary,
                    deeper: Some(deeper),
                });
            }
        }

        self.record_lookup(false);
        PrefixLookup::Miss(prefix_hashes)
    }

    /// Insert prefix entries at every special-token boundary (e.g. to pre-seed the cache).
    pub fn insert_at_boundaries<E: Encoder + ?Sized>(
        &self,
        input: &str,
        tokenizer: &E,
    ) -> anyhow::Result<()> {
        let boundaries = self.boundaries(input);
        if boundaries.is_empty() {
            return Ok(());
        }
        let hashes: Vec<_> = hash_prefixes(self.hasher(), input, &boundaries).collect();
        let mut tokens = Vec::new();
        self.populate_nodes(input, None, 0, &hashes, tokenizer, &mut tokens)?;
        Ok(())
    }

    /// Miss-path encode: tokenize `input` exactly once, caching a node at every
    /// special-token boundary as we go, and return the full token-id vector.
    ///
    /// The concatenation of the per-segment encodes equals an uncached `encode(input)`
    /// because special tokens are atomic in BPE — the same invariant the hit path relies
    /// on. Returns token-ids only; the caller wraps them in [`crate::Encoding::Sp`].
    pub fn populate_and_encode<E: Encoder + ?Sized>(
        &self,
        input: &str,
        tokenizer: &E,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        let boundaries = self.boundaries(input);
        self.populate_and_encode_with_hashes(
            input,
            hash_prefixes(self.hasher(), input, &boundaries),
            tokenizer,
        )
    }

    /// Populate a miss using sorted boundary hashes, then encode the tail.
    /// All offsets and digests must describe this same input.
    pub(super) fn populate_and_encode_with_hashes<E: Encoder + ?Sized>(
        &self,
        input: &str,
        prefix_hashes: impl Iterator<Item = (usize, Blake3Hash)>,
        tokenizer: &E,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        let hashes: Vec<_> = prefix_hashes.collect();
        let mut tokens = Vec::new();
        let last = self.populate_nodes(input, None, 0, &hashes, tokenizer, &mut tokens)?;
        if last == 0 {
            return Ok(tokenizer.encode(input)?.token_ids().to_vec());
        }
        tokens.extend_from_slice(tokenizer.encode(&input[last..])?.token_ids());
        Ok(tokens)
    }

    /// Tokenize `input[start..]` up to its last boundary in `boundaries` (ascending, all
    /// deeper than `start`, digests of `input[..boundary]`), appending the tokens to `out`
    /// (which holds the tokens of `input[..start]`, i.e. `parent`'s cumulative tokens) and
    /// caching one node per boundary as a child chain of `parent`. Returns the last boundary
    /// tokenized (`start` if none). Nodes cached before an encode failure stay cached: each
    /// holds the exact tokens of its own prefix.
    fn populate_nodes<E: Encoder + ?Sized>(
        &self,
        input: &str,
        mut parent: Option<Arc<PrefixNode>>,
        start: usize,
        boundaries: &[(usize, Blake3Hash)],
        tokenizer: &E,
        out: &mut Vec<TokenIdType>,
    ) -> anyhow::Result<usize> {
        debug_assert_eq!(parent.as_ref().map_or(0, |p| p.len()), out.len());
        let skip = boundaries.len().saturating_sub(MAX_NEW_NODES_PER_ENCODE);
        let mut last = start;
        for &(boundary_pos, hash_bytes) in &boundaries[skip..] {
            debug_assert!(boundary_pos > last);
            debug_assert_eq!(
                hash_bytes,
                self.hash_prefix(&input.as_bytes()[..boundary_pos])
            );
            // Incremental tokenization of the text since the previous cached boundary.
            let seg = tokenizer.encode(&input[last..boundary_pos])?;
            out.extend_from_slice(seg.token_ids());
            let node = Arc::new(PrefixNode::new(parent.take(), hash_bytes, seg.token_ids()));
            debug_assert_eq!(node.len(), out.len());
            self.insert_node(hash_bytes, node.clone());
            parent = Some(node);
            last = boundary_pos;
        }
        Ok(last)
    }

    /// Extend the cache on a *partial* hit so the next turn of a growing conversation
    /// hits deeper: tokenize the remaining suffix segment by segment, cache a node at
    /// **every** special-token boundary deeper than the match, and return the full merged
    /// token vector.
    ///
    /// Caching every boundary (not just the deepest) matters when the next request is not a
    /// pure append: if it rewrites the last message, it still shares the boundary in front
    /// of that message, which is now cached. Nodes store deltas, so this costs the suffix's
    /// own tokens, not one cumulative vector per boundary.
    ///
    /// Note: unlike the read-only fast path, this **writes** to the cache on a hit.
    pub fn extend_after_match<E: Encoder + ?Sized>(
        &self,
        input: &str,
        prefix_tokens: Arc<[TokenIdType]>,
        prefix_len: usize,
        deepest_boundary: usize,
        tokenizer: &E,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        let key = self.hash_prefix(&input.as_bytes()[..prefix_len]);
        let node = match self.cache.cache.get(&key) {
            Some(entry) if entry.node.len() == prefix_tokens.len() => entry.node,
            _ => Arc::new(PrefixNode::new(None, key, &prefix_tokens)),
        };
        self.extend_after_match_with_hash(
            input,
            PrefixMatch {
                node,
                prefix_len,
                deepest_boundary,
                deeper: None,
            },
            tokenizer,
        )
    }

    /// Extend a partial hit, reusing lookup's boundary digests for the new nodes.
    /// `matched` must describe this same input.
    pub(super) fn extend_after_match_with_hash<E: Encoder + ?Sized>(
        &self,
        input: &str,
        matched: PrefixMatch,
        tokenizer: &E,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        let PrefixMatch {
            node,
            prefix_len,
            deepest_boundary: _,
            deeper,
        } = matched;
        let deeper = match deeper {
            Some(deeper) => deeper,
            None => {
                let boundaries: Vec<usize> = self
                    .boundaries(input)
                    .into_iter()
                    .filter(|&b| b > prefix_len)
                    .collect();
                let mut hasher = self.hasher();
                hasher.update(&input.as_bytes()[..prefix_len]);
                let mut last = prefix_len;
                boundaries
                    .into_iter()
                    .map(|b| {
                        hasher.update(&input.as_bytes()[last..b]);
                        last = b;
                        (b, *hasher.finalize().as_bytes())
                    })
                    .collect()
            }
        };
        // Reserve for the cached prefix plus a generous estimate of the suffix.
        let mut tokens = node.to_vec_with_capacity((input.len() - prefix_len) / 2 + 16);
        let last = self.populate_nodes(input, Some(node), prefix_len, &deeper, tokenizer, &mut tokens)?;
        // Boundaries exclude input.len(), so the trailing segment is nonempty.
        tokens.extend_from_slice(tokenizer.encode(&input[last..])?.token_ids());
        Ok(tokens)
    }

    /// Partial hit without extension: the cached prefix plus one encode of the suffix.
    pub(super) fn encode_after_match<E: Encoder + ?Sized>(
        &self,
        input: &str,
        matched: PrefixMatch,
        tokenizer: &E,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        let suffix = tokenizer.encode(&input[matched.prefix_len..])?;
        let mut tokens = matched.node.to_vec_with_capacity(suffix.token_ids().len());
        tokens.extend_from_slice(suffix.token_ids());
        Ok(tokens)
    }

    fn storage_stats(&self) -> SharedTokenizerCacheStats {
        if self.shared {
            self.cache.namespace_stats(&self.namespace_hash)
        } else {
            self.cache.stats()
        }
    }

    /// Number of live entries. Shared caches scan this namespace after maintenance;
    /// private caches use Moka's entry count. Concurrent writes can change the result.
    pub fn len(&self) -> usize {
        self.storage_stats().entries
    }

    pub fn is_empty(&self) -> bool {
        if !self.shared {
            return self.len() == 0;
        }
        self.cache.cache.run_pending_tasks();
        !self
            .cache
            .cache
            .iter()
            .any(|(_, entry)| entry.namespace == self.namespace_hash)
    }

    pub fn stats(&self) -> L1CacheStats {
        let storage = self.storage_stats();
        let hits = self.hits.load(Ordering::Relaxed);
        let misses = self.misses.load(Ordering::Relaxed);
        let total_requests = hits + misses;

        L1CacheStats {
            hits,
            misses,
            entries: storage.entries,
            memory_bytes: storage.memory_bytes,
            hit_rate: if total_requests > 0 {
                hits as f64 / total_requests as f64
            } else {
                0.0
            },
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct L1CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    pub memory_bytes: usize,
    pub hit_rate: f64,
}


#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{HuggingFaceTokenizer, traits::Tokenizer};

    // TinyLlama: real Llama BPE with `<s>` and `</s>` as added tokens with
    // `special: true, normalized: false` — atomic in BPE, safe boundary points.
    const TINYLLAMA_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/sample-models/TinyLlama_v1.1/tokenizer.json"
    );

    const SPECIALS: &[&str] = &["<s>", "</s>"];

    fn load_tokenizer() -> Arc<dyn Tokenizer> {
        Arc::new(HuggingFaceTokenizer::from_file(TINYLLAMA_PATH).expect("load TinyLlama"))
    }

    /// An `L1Cache` over the TinyLlama [`SPECIALS`] with the given byte budget.
    fn test_cache(max_memory: usize) -> L1Cache {
        L1Cache::new(
            max_memory,
            SPECIALS.iter().map(|s| (*s).to_string()).collect(),
        )
    }

    #[test]
    fn prefix_hash_length_delimits_the_namespace() {
        let storage = SharedTokenizerCache::new(1024);
        let mut hashes = Vec::new();
        for (namespace, prefix) in [("", "abc"), ("a", "bc"), ("ab", "c")] {
            let cache = L1Cache::new_with_cache(storage.clone(), vec![], namespace.as_bytes());
            let bytes = [
                (namespace.len() as u64).to_le_bytes().as_slice(),
                namespace.as_bytes(),
                prefix.as_bytes(),
            ]
            .concat();
            let expected = *blake3::hash(&bytes).as_bytes();
            assert_eq!(cache.hash_prefix(prefix.as_bytes()), expected);
            assert!(!hashes.contains(&expected));
            hashes.push(expected);
        }
    }

    #[test]
    fn boundaries_are_after_each_special_token_occurrence() {
        let input = "<s>system\nHi</s><s>user\nHello</s>";
        let bounds = find_special_token_boundaries(input, SPECIALS);
        // Drop the trailing boundary (==text.len()), so 3 not 4 boundaries.
        assert_eq!(bounds.len(), 3);
        for w in bounds.windows(2) {
            assert!(w[0] < w[1], "boundaries must be strictly increasing");
        }
        assert!(bounds.iter().all(|&b| b < input.len()));
    }

    #[test]
    fn no_special_tokens_yields_no_boundaries() {
        assert!(find_special_token_boundaries("plain text", &[]).is_empty());
    }

    #[test]
    fn unsafe_overlap_detects_containment_crossing_and_self_overlap() {
        let cases = [
            (vec!["〈|", "〈|EOS|〉"], Some(("〈|", "〈|EOS|〉"))),
            (vec!["ab", "bc"], Some(("ab", "bc"))),
            (vec!["|◊|"], Some(("|◊|", "|◊|"))),
            (vec!["<s>", "<s>"], None),
        ];

        for (tokens, expected) in cases {
            let tokens: Vec<String> = tokens.into_iter().map(String::from).collect();
            assert_eq!(first_unsafe_overlap(&tokens), expected);
        }
    }

    #[test]
    fn llama_numbered_special_tokens_do_not_trigger_overlap_guard() {
        let mut llama: Vec<String> = [
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        llama.extend((0..251).map(|id| format!("<|reserved_special_token_{id}|>")));

        assert_eq!(first_unsafe_overlap(&llama), None);
    }

    #[test]
    fn insert_then_lookup_finds_shared_prefix() {
        let cache = test_cache(1024 * 1024);
        let tokenizer = load_tokenizer();

        let warm = "<s>system\nYou are helpful.</s><s>user\nHi</s>";
        cache
            .insert_at_boundaries(warm, tokenizer.as_ref())
            .unwrap();
        assert!(!cache.is_empty());

        let target = "<s>system\nYou are helpful.</s><s>user\nDifferent question</s>";
        let (tokens, offset, _deepest) = cache
            .longest_prefix_match(target)
            .expect("shared prefix should match");
        assert!(offset > 0);
        assert!(!tokens.is_empty());
    }

    #[test]
    fn miss_increments_misses_counter() {
        let cache = test_cache(1024 * 1024);
        assert!(
            cache
                .longest_prefix_match("plain text no specials")
                .is_none()
        );
        assert_eq!(cache.stats().misses, 1);
    }

    #[test]
    fn hit_increments_hits_counter() {
        let cache = test_cache(1024 * 1024);
        let tokenizer = load_tokenizer();
        let warm = "<s>system\nA.</s><s>user\nB</s>";
        cache
            .insert_at_boundaries(warm, tokenizer.as_ref())
            .unwrap();
        let _ = cache.longest_prefix_match(warm);
        assert!(cache.stats().hits >= 1);
    }

    #[test]
    fn merge_invariant_holds_against_uncached_encode() {
        // Load-bearing correctness check: cached prefix + fresh suffix encode must
        // equal plain encode of the full input. Relies on `<s>`/`</s>` being atomic
        // in TinyLlama's BPE (they are).
        let cache = test_cache(1024 * 1024);
        let tokenizer = load_tokenizer();

        let template = "<s>system\nYou are helpful.</s><s>user\n";
        let warm = format!("{template}First.</s>");
        cache
            .insert_at_boundaries(&warm, tokenizer.as_ref())
            .unwrap();

        let target = format!("{template}A completely different second question.</s>");
        let (prefix_tokens, prefix_len, _deepest) = cache
            .longest_prefix_match(&target)
            .expect("should find prefix");

        let suffix = &target[prefix_len..];
        let suffix_enc = tokenizer.encode(suffix).unwrap();
        // longest_prefix_match returns the shared `Arc<[u32]>`; copy into a Vec to append the suffix.
        let mut merged = prefix_tokens.to_vec();
        merged.extend_from_slice(suffix_enc.token_ids());

        let plain = tokenizer.encode(&target).unwrap();
        assert_eq!(
            merged,
            plain.token_ids(),
            "merged tokens must equal plain encode"
        );
    }

    #[test]
    fn eviction_respects_memory_budget() {
        // 4 KB budget — tight enough to force eviction after a few inserts.
        let cache = test_cache(4 * 1024);
        let tokenizer = load_tokenizer();
        for i in 0..50 {
            let input =
                format!("<s>system\nPersona {i} chatty.</s><s>user\nTurn {i} content here.</s>");
            cache
                .insert_at_boundaries(&input, tokenizer.as_ref())
                .unwrap();
        }
        let stats = cache.stats();
        assert!(
            stats.memory_bytes <= 4 * 1024,
            "memory_bytes={} exceeds budget",
            stats.memory_bytes
        );
    }

    #[test]
    fn concurrent_inserts_and_lookups_do_not_corrupt() {
        use std::thread;

        let cache = Arc::new(test_cache(1024 * 1024));
        let tokenizer = load_tokenizer();

        let mut handles = vec![];
        for i in 0..10 {
            let cache_c = cache.clone();
            let tok = tokenizer.clone();
            handles.push(thread::spawn(move || {
                let input = format!("<s>system\nThread {i}.</s><s>user\nThread {i} body.</s>");
                cache_c.insert_at_boundaries(&input, tok.as_ref()).unwrap();
                let r = cache_c.longest_prefix_match(&input);
                assert!(r.is_some(), "thread {i} expected match after insert");
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(cache.stats().memory_bytes > 0);
        assert!(cache.stats().hits >= 10);
    }

    /// Build an append-only multi-turn conversation. `turns[i]` is the full prompt at
    /// turn `i`: the system prompt, `i + 1` completed user/assistant exchanges, and a
    /// diverging open user turn (no trailing special, so the deepest boundary is the
    /// `<s>` that opens it). Each `turns[i]` shares a strictly longer `</s>`-bounded
    /// prefix with `turns[i + 1]`.
    fn growing_chat_turns(n: usize) -> Vec<String> {
        let mut convo = String::from("<s>system\nYou are a helpful assistant.</s>");
        let mut turns = Vec::with_capacity(n);
        for i in 0..n {
            convo.push_str(&format!(
                "<s>user\nQuestion {i} please answer it.</s><s>assistant\nDetailed answer {i} follows here.</s>"
            ));
            turns.push(format!("{convo}<s>user\nFollow-up {i}"));
        }
        turns
    }

    #[test]
    fn extend_on_hit_advances_match_depth_each_turn() {
        // The load-bearing behavioral proof. Without extension the match offset is
        // pinned at turn-1 depth (hits never insert); with extension it advances every
        // turn, so the suffix re-tokenized per turn shrinks instead of growing.
        let tok = load_tokenizer();
        let turns = growing_chat_turns(5);

        // EXTEND OFF: seed turn 0 via the miss path, then only look up (never insert).
        let off = test_cache(8 * 1024 * 1024);
        off.insert_at_boundaries(&turns[0], tok.as_ref()).unwrap();
        let pinned = off.longest_prefix_match(&turns[1]).expect("hit").1;
        for t in &turns[1..] {
            let (_toks, offset, _deepest) = off.longest_prefix_match(t).expect("hit");
            assert_eq!(
                offset, pinned,
                "extend-off offset must stay pinned at turn-1 depth"
            );
        }

        // EXTEND ON: each hit caches the deepest boundary, so the next turn hits deeper.
        let on = test_cache(8 * 1024 * 1024);
        on.insert_at_boundaries(&turns[0], tok.as_ref()).unwrap();
        let mut prev = 0usize;
        for (i, t) in turns.iter().enumerate().skip(1) {
            let (prefix_tokens, offset, deepest) = on.longest_prefix_match(t).expect("hit");
            assert!(
                offset > prev,
                "turn {i}: extend-on offset {offset} must exceed previous {prev}"
            );
            prev = offset;

            // Extending must also preserve byte-exact correctness vs an uncached encode.
            let merged = on
                .extend_after_match(t, prefix_tokens, offset, deepest, tok.as_ref())
                .unwrap();
            let plain = tok.encode(t).unwrap();
            assert_eq!(
                merged,
                plain.token_ids(),
                "turn {i}: extend merge must equal plain encode"
            );
        }

        assert!(
            prev > pinned,
            "extend-on frontier ({prev}) must reach deeper than pinned extend-off depth ({pinned})"
        );
    }

    #[test]
    fn extend_on_hit_respects_budget_and_stays_correct() {
        // Tiny budget forces eviction (and over-budget skips) while extending; every
        // turn's encode must stay correct and memory must stay within budget.
        let tok = load_tokenizer();
        let cache = test_cache(4 * 1024);
        let turns = growing_chat_turns(20);
        cache.insert_at_boundaries(&turns[0], tok.as_ref()).unwrap();

        for t in &turns[1..] {
            let merged = match cache.longest_prefix_match(t) {
                Some((prefix_tokens, offset, deepest)) => cache
                    .extend_after_match(t, prefix_tokens, offset, deepest, tok.as_ref())
                    .unwrap(),
                None => {
                    // Full miss under eviction pressure — mirror the miss path.
                    let enc = tok.encode(t).unwrap();
                    cache.insert_at_boundaries(t, tok.as_ref()).unwrap();
                    enc.token_ids().to_vec()
                }
            };
            let plain = tok.encode(t).unwrap();
            assert_eq!(
                merged,
                plain.token_ids(),
                "encode must stay correct under eviction pressure"
            );
            assert!(
                cache.stats().memory_bytes <= 4 * 1024,
                "memory_bytes={} exceeds budget",
                cache.stats().memory_bytes
            );
        }
    }

    #[test]
    fn concurrent_extend_on_hit_does_not_corrupt() {
        use std::thread;

        let tok = load_tokenizer();
        let cache = Arc::new(test_cache(8 * 1024 * 1024));
        let turns = growing_chat_turns(8);
        // Seed turn 0 so every thread gets at least a partial hit.
        cache.insert_at_boundaries(&turns[0], tok.as_ref()).unwrap();

        let mut handles = vec![];
        for _ in 0..8 {
            let cache_c = cache.clone();
            let tok_c = tok.clone();
            let turns_c = turns.clone();
            handles.push(thread::spawn(move || {
                for t in &turns_c[1..] {
                    if let PrefixLookup::Hit(matched) = cache_c.lookup_prefix(t) {
                        let merged = cache_c
                            .extend_after_match_with_hash(t, matched, tok_c.as_ref())
                            .unwrap();
                        let plain = tok_c.encode(t).unwrap();
                        assert_eq!(
                            merged,
                            plain.token_ids(),
                            "concurrent extend must stay correct"
                        );
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(cache.stats().memory_bytes > 0);
    }

    #[test]
    fn extend_after_match_persists_every_deeper_boundary() {
        let tok = load_tokenizer();
        for unicode in [false, true] {
            let turns: Vec<_> = growing_chat_turns(3)
                .into_iter()
                .map(|t| {
                    if unicode {
                        t.replace("system", "system 世界 🦀")
                    } else {
                        t
                    }
                })
                .collect();

            let cache = test_cache(8 * 1024 * 1024);
            cache.insert_at_boundaries(&turns[0], tok.as_ref()).unwrap();

            let PrefixLookup::Hit(matched) = cache.lookup_prefix(&turns[1]) else {
                panic!("partial hit on turns[1]");
            };
            let prefix_len = matched.prefix_len;
            let deepest_boundary = matched.deepest_boundary;
            assert!(deepest_boundary > prefix_len);
            let deeper: Vec<usize> = find_special_token_boundaries(&turns[1], SPECIALS)
                .into_iter()
                .filter(|&b| b > prefix_len)
                .collect();
            assert_eq!(*deeper.last().unwrap(), deepest_boundary);
            assert_eq!(
                matched.deeper.as_ref().unwrap().iter().map(|&(b, _)| b).collect::<Vec<_>>(),
                deeper
            );
            let entries_before = cache.stats().entries;

            let merged = cache
                .extend_after_match_with_hash(&turns[1], matched, tok.as_ref())
                .unwrap();
            assert_eq!(merged, tok.encode(&turns[1]).unwrap().token_ids());

            assert_eq!(
                cache.stats().entries,
                entries_before + deeper.len(),
                "extend must persist one node per deeper boundary"
            );
            for &b in &deeper {
                let hash = cache.hash_prefix(&turns[1].as_bytes()[..b]);
                let saved = cache.cache.cache.get(&hash).expect("deeper boundary cached");
                assert_eq!(
                    &*saved.tokens(),
                    tok.encode(&turns[1][..b]).unwrap().token_ids(),
                    "persisted node tokens must equal the uncached encode of its prefix"
                );
            }

            let (_saved_tokens, saved_offset, _deepest) = cache
                .longest_prefix_match(&turns[1])
                .expect("hit after extend");
            assert_eq!(
                saved_offset, deepest_boundary,
                "lookup must now hit at the just-saved deepest boundary"
            );
        }
    }

    /// A client that rewrites the previous request's last message (agentic replays that
    /// re-cut the last block, edited turns): the next request diverges inside that message,
    /// so the previous request's deepest boundary never matches. The boundary in front of
    /// the rewritten message was cached by the previous request and must be hit.
    #[test]
    fn rewritten_last_message_hits_the_boundary_before_it() {
        let tok = load_tokenizer();
        let cache = test_cache(8 * 1024 * 1024);
        let history = "<s>system\nYou are a helpful assistant.</s><s>user\nQuestion zero.</s><s>assistant\nAnswer zero.</s>";
        let turn_a = format!("{history}<s>user\nA long tool result, first version of the text</s><s>assistant\n");
        let turn_b = format!(
            "{history}<s>user\nA long tool result, second version</s><s>assistant\nStand-in.</s><s>user\nNew input</s><s>assistant\n"
        );
        for (i, input) in [&turn_a, &turn_a, &turn_b, &turn_b].into_iter().enumerate() {
            let got = match cache.lookup_prefix(input) {
                PrefixLookup::Hit(m) => {
                    if i == 2 {
                        let expected = history.len() + "<s>".len();
                        assert_eq!(m.prefix_len, expected, "must hit before the rewritten message");
                    }
                    cache.extend_after_match_with_hash(input, m, tok.as_ref()).unwrap()
                }
                PrefixLookup::Miss(h) => {
                    assert_eq!(i, 0, "only the first request may miss");
                    cache
                        .populate_and_encode_with_hashes(input, h.into_iter(), tok.as_ref())
                        .unwrap()
                }
            };
            assert_eq!(got, tok.encode(input).unwrap().token_ids());
        }
    }

    #[test]
    fn deep_chain_drops_without_recursion() {
        let mut node: Option<Arc<PrefixNode>> = None;
        for i in 0..1_000_000u32 {
            node = Some(Arc::new(PrefixNode::new(node.take(), [0; 32], &[i])));
        }
        let node = node.unwrap();
        assert_eq!(node.len(), 1_000_000);
        assert_eq!(node.tokens()[999_999], 999_999);
        drop(node);
    }

    #[test]
    fn lru_policy_admits_new_entries_when_full() {
        let tok = load_tokenizer();
        let storage = SharedTokenizerCache::with_policy(2 * 1024, TokenizerCachePolicy::Lru);
        let cache = L1Cache::new_with_cache(
            storage,
            SPECIALS.iter().map(|s| (*s).to_string()).collect(),
            b"ns",
        );
        for i in 0..200 {
            let input = format!("<s>system\nPersona {i}.</s><s>user\nTurn {i} content here.</s><s>x");
            cache.insert_at_boundaries(&input, tok.as_ref()).unwrap();
            let (_t, offset, _d) = cache.longest_prefix_match(&input).expect("just inserted");
            assert_eq!(offset, input.len() - 1);
        }
        assert!(cache.stats().memory_bytes <= 2 * 1024);
    }

    #[test]
    fn extend_without_deeper_boundary_does_not_insert() {
        let tok = load_tokenizer();
        let cache = test_cache(8 * 1024 * 1024);
        cache.insert_at_boundaries("<s>seed", tok.as_ref()).unwrap();
        for input in ["<s>世界", "<s>世界</s>"] {
            let PrefixLookup::Hit(matched) = cache.lookup_prefix(input) else {
                panic!("expected hit");
            };
            assert_eq!(matched.prefix_len, matched.deepest_boundary);
            let entries = cache.len();
            let merged = cache
                .extend_after_match_with_hash(input, matched, tok.as_ref())
                .unwrap();
            assert_eq!(merged, tok.encode(input).unwrap().token_ids());
            assert_eq!(cache.len(), entries);
        }
    }

    struct FailAt {
        call: std::sync::atomic::AtomicUsize,
        fail_at: usize,
    }
    impl Encoder for FailAt {
        fn encode(&self, _: &str) -> crate::Result<crate::Encoding> {
            if self.call.fetch_add(1, Ordering::Relaxed) == self.fail_at {
                anyhow::bail!("suffix failed");
            }
            Ok(crate::Encoding::Sp(vec![1]))
        }
        fn encode_batch(&self, inputs: &[&str]) -> crate::Result<Vec<crate::Encoding>> {
            inputs.iter().map(|s| self.encode(s)).collect()
        }
    }

    #[test]
    fn extend_failure_keeps_only_completed_nodes() {
        let tok = load_tokenizer();
        let input = "<s>世界</s><s>tail";
        for fail_at in [0, 1] {
            let cache = test_cache(8 * 1024 * 1024);
            cache.insert_at_boundaries("<s>seed", tok.as_ref()).unwrap();
            let PrefixLookup::Hit(matched) = cache.lookup_prefix(input) else {
                panic!("expected hit");
            };
            let entries = cache.len();
            let error = cache
                .extend_after_match_with_hash(
                    input,
                    matched,
                    &FailAt {
                        call: 0.into(),
                        fail_at,
                    },
                )
                .unwrap_err();
            assert_eq!(error.to_string(), "suffix failed");
            // Nodes completed before the failing encode stay cached (each is exact).
            assert_eq!(cache.len(), entries + fail_at);
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    fn reused_hashes_reject_mismatched_input_before_insertion() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let tok = load_tokenizer();
        let cache = test_cache(8 * 1024 * 1024);
        cache.insert_at_boundaries("<s>seed", tok.as_ref()).unwrap();
        let PrefixLookup::Hit(matched) = cache.lookup_prefix("<s>世界</s><s>tail") else {
            panic!("expected hit");
        };
        let entries = cache.len();
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                cache.extend_after_match_with_hash("<s>日本</s><s>tail", matched, tok.as_ref())
            }))
            .is_err()
        );
        assert_eq!(cache.len(), entries);

        let cache = test_cache(8 * 1024 * 1024);
        let PrefixLookup::Miss(hashes) = cache.lookup_prefix("a<s>世界</s>tail") else {
            panic!("expected miss");
        };
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                cache.populate_and_encode_with_hashes(
                    "b<s>世界</s>tail",
                    hashes.into_iter(),
                    tok.as_ref(),
                )
            }))
            .is_err()
        );
        assert!(cache.is_empty());
    }

    #[test]
    fn boundaries_detected_for_multibyte_deepseek_tool_tokens() {
        // `find_special_token_boundaries` keys off byte offsets; DeepSeek's tool tokens use
        // multibyte code points (｜ = U+FF5C, ▁ = U+2581, 3 bytes each). A boundary must
        // land immediately after each occurrence at a valid char boundary, so the cache can
        // split a tool-call block at its special tokens without panicking on a slice.
        let specials = &["<｜tool▁calls▁begin｜>", "<｜tool▁call▁end｜>"];
        let text = "<｜tool▁calls▁begin｜>payload<｜tool▁call▁end｜>tail";
        let bounds = find_special_token_boundaries(text, specials);

        let after_begin = "<｜tool▁calls▁begin｜>".len();
        let after_end = text.find("<｜tool▁call▁end｜>").unwrap() + "<｜tool▁call▁end｜>".len();
        assert_eq!(bounds, vec![after_begin, after_end]);
        for &b in &bounds {
            assert!(
                text.is_char_boundary(b),
                "boundary {b} is not a char boundary"
            );
            let _ = &text[..b]; // must not panic
        }
    }

    fn populate_miss<E: Encoder + ?Sized>(
        cache: &L1Cache,
        input: &str,
        tokenizer: &E,
        reuse_hashes: bool,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        if reuse_hashes {
            let PrefixLookup::Miss(hashes) = cache.lookup_prefix(input) else {
                panic!("expected miss");
            };
            cache.populate_and_encode_with_hashes(input, hashes.into_iter(), tokenizer)
        } else {
            cache.populate_and_encode(input, tokenizer)
        }
    }

    #[test]
    fn populate_and_encode_matches_uncached_and_seeds_cache() {
        let tok = load_tokenizer();
        for input in [
            "<s>system\nYou are helpful.</s><s>user\nHello there, friend.</s>",
            "<s>system\n世界 🦀</s><s>user\nこんにちは</s>tail",
        ] {
            let plain = tok.encode(input).unwrap();
            let boundaries = find_special_token_boundaries(input, SPECIALS);
            for reuse_hashes in [false, true] {
                let cache = test_cache(8 * 1024 * 1024);
                let got = populate_miss(&cache, input, tok.as_ref(), reuse_hashes).unwrap();
                assert_eq!(
                    got,
                    plain.token_ids(),
                    "fused miss encode must equal uncached encode"
                );

                let mut expected_bytes = 0;
                for &boundary in &boundaries {
                    let hash = cache.hash_prefix(&input.as_bytes()[..boundary]);
                    let saved = cache
                        .cache
                        .cache
                        .get(&hash)
                        .expect("every prefix is cached");
                    let expected = tok.encode(&input[..boundary]).unwrap();
                    assert_eq!(&*saved.tokens(), expected.token_ids());
                    expected_bytes = size_of_val(expected.token_ids());
                }
                let stats = cache.stats();
                assert_eq!(stats.entries, boundaries.len());
                assert_eq!(stats.memory_bytes, expected_bytes);
                assert_eq!(stats.hits, 0);
                assert_eq!(stats.misses, u64::from(reuse_hashes));
                let (_t, offset, deepest) = cache
                    .longest_prefix_match(input)
                    .expect("hit after populate");
                assert_eq!(offset, *boundaries.last().unwrap());
                assert_eq!(deepest, offset);
            }
        }
    }

    #[test]
    fn populate_and_encode_handles_inputs_without_special_tokens() {
        let tok = load_tokenizer();
        for input in ["", "plain text with no special tokens at all", "<s>"] {
            for reuse_hashes in [false, true] {
                let cache = test_cache(8 * 1024 * 1024);
                let got = populate_miss(&cache, input, tok.as_ref(), reuse_hashes).unwrap();
                let plain = tok.encode(input).unwrap();
                assert_eq!(got, plain.token_ids());
                assert!(cache.is_empty(), "nothing cacheable without boundaries");
                assert_eq!(cache.stats().misses, u64::from(reuse_hashes));
            }
        }
    }

    #[test]
    fn populate_and_encode_handles_trailing_special_token() {
        // The boundary at input.len() is excluded, leaving the final `</s>` in the tail.
        let tok = load_tokenizer();
        let input = "<s>system\nDone.</s>";
        for reuse_hashes in [false, true] {
            let cache = test_cache(8 * 1024 * 1024);
            let got = populate_miss(&cache, input, tok.as_ref(), reuse_hashes).unwrap();
            let plain = tok.encode(input).unwrap();
            assert_eq!(
                got,
                plain.token_ids(),
                "tail-segment assembly must be exact"
            );
        }
    }

    #[test]
    fn miss_encode_failure_retains_only_completed_prefixes() {
        let input = "<s>世界</s><s>tail";
        let boundaries = find_special_token_boundaries(input, SPECIALS);
        for fail_at in 0..=boundaries.len() {
            for reuse_hashes in [false, true] {
                let cache = test_cache(8 * 1024 * 1024);
                let encoder = FailAt {
                    call: 0.into(),
                    fail_at,
                };
                let error = populate_miss(&cache, input, &encoder, reuse_hashes).unwrap_err();
                assert_eq!(error.to_string(), "suffix failed");
                assert_eq!(cache.len(), fail_at);
                for (index, &boundary) in boundaries.iter().enumerate() {
                    let hash = cache.hash_prefix(&input.as_bytes()[..boundary]);
                    let saved = cache.cache.cache.get(&hash);
                    if index < fail_at {
                        assert_eq!(&*saved.unwrap().tokens(), vec![1; index + 1]);
                    } else {
                        assert!(saved.is_none());
                    }
                }
            }
        }
    }
}
