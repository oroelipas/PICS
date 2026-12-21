"""Inference-only context KV reuse for pinned TabDPT-Turbo 1.2.0.

Cache lifetime is one predict_proba invocation (one ensemble permutation).
The context-only attention mask makes layer context states independent of queries.
No site-packages mutation, checkpoint change or approximate context reduction.
"""
from contextlib import contextmanager
from importlib.metadata import version
import math

import torch
import torch.nn.functional as F
from tabdpt import TabDPTClassifier
from tabdpt.utils import flash_context, maskmean, maskstd


def _clip_statistics(context, sigma):
    mask = ~torch.isnan(context)
    mean = maskmean(context, mask, dim=0)
    cutoff = sigma * maskstd(context, mask, dim=0)
    mask = mask & (cutoff >= torch.abs(context - mean))
    cutoff = sigma * maskstd(context, mask, dim=0)
    return mean - cutoff, mean + cutoff


def _preprocess_context(context, sigma):
    low1, high1 = _clip_statistics(context, sigma)
    context = torch.clip(context, low1, high1)
    mask = ~torch.isnan(context)
    mean = maskmean(context, mask, dim=0)
    std = maskstd(context, mask, dim=0) + 1e-6
    context = (context - mean) / std
    low2, high2 = _clip_statistics(context, sigma)
    context = torch.nan_to_num(torch.clip(context, low2, high2), nan=0., posinf=0., neginf=0.)
    return context, (low1, high1, mean, std, low2, high2)


def _preprocess_queries(queries, statistics):
    low1, high1, mean, std, low2, high2 = statistics
    queries = (torch.clip(queries, low1, high1) - mean) / std
    return torch.nan_to_num(torch.clip(queries, low2, high2), nan=0., posinf=0., neginf=0.)


def _keys_values(layer, context, labels):
    # Internally (B, L, D), matching the pinned upstream layer.
    hidden = layer.attn_norm(context.transpose(0, 1))
    batch, count, _ = hidden.shape
    keys = layer.k_proj(hidden).view(batch, count, layer.num_heads, layer.head_dim).transpose(1, 2)
    values = layer.v_proj(torch.cat([hidden, labels.transpose(0, 1)], dim=-1))
    values = values.view(batch, count, layer.num_heads, layer.head_dim).transpose(1, 2)
    return layer.k_norm(keys), values


def _advance(layer, rows, keys, values, context_count):
    rows = rows.transpose(0, 1)
    batch, count, _ = rows.shape
    query = layer.q_proj(layer.attn_norm(rows))
    gate = torch.sigmoid(layer.q_gate(query))
    query = query.view(batch, count, layer.num_heads, layer.head_dim).transpose(1, 2)
    query = layer.q_norm(query)
    beta = layer.get_scale_param(context_count, device=query.device, dtype=query.dtype)
    attended = F.scaled_dot_product_attention(query, keys, values, scale=(1./math.sqrt(layer.head_dim))*beta)
    attended = attended.transpose(1, 2) * gate.unsqueeze(-1)
    attended = layer.out_proj(attended.reshape(batch, count, layer.num_heads*layer.head_dim))
    residual = attended + layer.ff(layer.ff_norm(rows + attended))
    return (rows + residual).transpose(0, 1)


class ContextKVForward:
    """Temporary callable for one fixed-context prediction, rebuilt after every fit."""
    def __init__(self, model):
        self.model = model
        self.cache = None
        self.entries = []
        self.builds = 0
        self.query_batches = 0

    def _build(self, context, labels):
        normalized, statistics = _preprocess_context(context, self.model.clip_sigma)
        state = self.model.enc_norm(self.model.encoder(normalized))
        thinking = self.model.n_thinking_rows
        if thinking:
            state = torch.cat([self.model.thinking_embed.unsqueeze(1).expand(thinking, state.shape[1], -1), state], dim=0)
        layers = []
        for index, layer in enumerate(self.model.transformer_encoder):
            embedded = self.model.y_encoders[index](labels.unsqueeze(-1))
            if thinking:
                embedded = torch.cat([embedded.new_zeros(thinking, embedded.shape[1], embedded.shape[-1]), embedded], dim=0)
            keys, values = _keys_values(layer, state, embedded)
            layers.append((keys, values))
            # The final context output is unused: only this layer's K/V serve queries.
            if index+1 < len(self.model.transformer_encoder):
                state = _advance(layer, state, keys, values, len(state))
        self.cache = (context.detach().clone(), labels.detach().clone(), statistics, layers)
        self.entries.append(self.cache)
        self.builds += 1

    def _build_with_first_queries(self, context, labels, queries):
        """Build each layer's context KV and advance the first query block together."""
        normalized, statistics = _preprocess_context(context, self.model.clip_sigma)
        context_state = self.model.enc_norm(self.model.encoder(normalized))
        query_state = self.model.enc_norm(self.model.encoder(_preprocess_queries(queries, statistics)))
        thinking = self.model.n_thinking_rows
        if thinking:
            context_state = torch.cat([self.model.thinking_embed.unsqueeze(1).expand(thinking, context_state.shape[1], -1), context_state], dim=0)
        layers = []
        for index, layer in enumerate(self.model.transformer_encoder):
            embedded = self.model.y_encoders[index](labels.unsqueeze(-1))
            if thinking:
                embedded = torch.cat([embedded.new_zeros(thinking, embedded.shape[1], embedded.shape[-1]), embedded], dim=0)
            keys, values = _keys_values(layer, context_state, embedded)
            layers.append((keys, values))
            if index + 1 < len(self.model.transformer_encoder):
                count = len(context_state)
                combined = _advance(layer, torch.cat([context_state, query_state], dim=0), keys, values, count)
                context_state, query_state = combined[:count], combined[count:]
            else:
                query_state = _advance(layer, query_state, keys, values, len(context_state))
        self.cache = (context.detach().clone(), labels.detach().clone(), statistics, layers)
        self.entries.append(self.cache)
        self.builds += 1
        return query_state

    @flash_context
    def forward(self, x_src, y_src, num_features):
        if self.model.training or torch.is_grad_enabled():
            raise RuntimeError("Context KV reuse is inference-only.")
        context_count = y_src.shape[1]
        context = x_src[:, :context_count].transpose(0, 1)
        labels = y_src.transpose(0, 1)
        # Large-class digit encodings change y within one prediction invocation.
        self.cache = next((entry for entry in self.entries
                           if context.shape == entry[0].shape and labels.shape == entry[1].shape
                           and bool(((context == entry[0]) | (torch.isnan(context) & torch.isnan(entry[0]))).all())
                           and torch.equal(labels, entry[1])), None)
        if self.cache is None:
            output = self._build_with_first_queries(context, labels, x_src[:, context_count:].transpose(0, 1))
            self.query_batches += 1
            return self.model.head(output.float())
        _, _, statistics, layers = self.cache
        queries = _preprocess_queries(x_src[:, context_count:].transpose(0, 1), statistics)
        state = self.model.enc_norm(self.model.encoder(queries))
        for layer, (keys, values) in zip(self.model.transformer_encoder, layers):
            state = _advance(layer, state, keys, values, context_count+self.model.n_thinking_rows)
        self.query_batches += 1
        return self.model.head(state.float())

    @property
    def use_flash(self):
        return self.model.use_flash


@contextmanager
def cached_context_forward(model, cache=None):
    """Restore the original forward and release all KV on success or failure."""
    original = model.forward
    compiled_call = getattr(model, "_compiled_call_impl", None)
    cached = cache if cache is not None else ContextKVForward(model)
    model.forward = cached.forward
    # nn.Module.compile wraps __call__; bypass its old graph during cached decoding.
    if compiled_call is not None:
        model._compiled_call_impl = None
    try:
        yield cached
    finally:
        model.forward = original
        if compiled_call is not None:
            model._compiled_call_impl = compiled_call
        if cache is None:
            cached.cache = None
            cached.entries.clear()


class CachedTabDPTClassifier(TabDPTClassifier):
    """Always reuse fixed-context KV when prediction has multiple query batches."""
    def fit(self, X, y):
        session = getattr(self, "_kv_session", None)
        if session is not None:
            session.cache = None
            session.entries.clear()
        self.last_kv_cache_stats_ = dict(enabled=False, builds=0, query_batches=0)
        return super().fit(X, y)

    @contextmanager
    def prediction_session(self):
        """Share train KV across an outer loop of contiguous query blocks."""
        existing = getattr(self, "_kv_session", None)
        if existing is not None:
            yield existing
            return
        session = ContextKVForward(self.model)
        self._kv_session = session
        try:
            yield session
        finally:
            session.cache = None
            session.entries.clear()
            self._kv_session = None

    @torch.inference_mode()
    def predict_proba(self, X, temperature=1., context_size=None, batch_size=None,
                      return_logits=False, seed=None, class_perm=None):
        if version("tabdpt") != "1.2.0":
            raise RuntimeError("KV reuse requires validated tabdpt==1.2.0.")
        size = batch_size if batch_size is not None else (4096 if self.device == "cpu" else 128*1024)
        context_limit = float("inf") if context_size is None else context_size
        shared = self._uses_stacked_context(context_limit)
        self.last_kv_cache_stats_ = dict(enabled=False, builds=0, query_batches=0)
        kwargs = dict(temperature=temperature, context_size=context_size, batch_size=batch_size,
                      return_logits=return_logits, seed=seed, class_perm=class_perm)
        session = getattr(self, "_kv_session", None)
        if (len(X) <= size and session is None) or not shared:
            # Retrieval changes context per query; a shared KV would be incorrect.
            return super().predict_proba(X, **kwargs)
        with cached_context_forward(self.model, cache=session) as cached:
            result = super().predict_proba(X, **kwargs)
            self.last_kv_cache_stats_ = dict(enabled=True, builds=cached.builds, query_batches=cached.query_batches)
        return result
