from tfm_cc.supervised_context_selection.evaluators import tabfm_classification_config
"""Inference adapters for pinned checkpoints; no weight or preprocessing changes."""
import math
import numpy as np
import torch
from torch.nn import functional as F

_NATIVE_MODELS={}


def make_classifier(backend, model, *, ensemble_batch_size=1, cache_context=False, native_model=None, stream_test=False, prediction_batch_size=512, power_workers=1):
    if backend == "tabicl":
        from tabicl import TabICLClassifier
        return TabICLClassifier(n_estimators=model.get("n_estimators", 8), random_state=model.get("random_state", 0), device=model.get("device", "cuda"),
            checkpoint_version=model["checkpoint_version"], model_path=model["checkpoint_path"],
            allow_auto_download=model.get("checkpoint_path") is None, batch_size=ensemble_batch_size, kv_cache=True, n_jobs=model.get("preprocessing_jobs",4))
    from tabfm import TabFMClassifier, tabfm_v1_0_0_pytorch as architecture
    from safetensors.torch import load_file
    from tabfm.src import classifier_and_regressor as implementation
    if power_workers>1:
        import functools
        from tabfm.src import classifier_and_regressor as implementation
        from .parallel_power_transformer import ParallelPowerTransformer
        implementation.PowerTransformer=functools.partial(ParallelPowerTransformer,n_jobs=power_workers)
    else:
        from sklearn.preprocessing import PowerTransformer
        implementation.PowerTransformer=PowerTransformer
    precision = model.get("precision", "float32")
    if precision not in ("float32", "bfloat16"):
        raise ValueError("Unsupported TabFM precision")
    dtype = torch.bfloat16 if precision == "bfloat16" else torch.float32
    if dtype == torch.bfloat16 and (not str(model.get("device", "cuda")).startswith("cuda")
                                   or not torch.cuda.is_bf16_supported(including_emulation=True)):
        raise ValueError("TabFM BF16 requires CUDA BF16 support (native or emulated)")
    key=(model['checkpoint_path'],model['checkpoint_sha256'],model.get("device", "cuda"), precision)
    native = native_model if native_model is not None else _NATIVE_MODELS.get(key)
    if native is None:
        # Every tensor is supplied by the strict checkpoint. Avoid allocating,
        # randomly initializing and then overwriting a second 6.5-GB CPU model.
        if model["checkpoint_path"] is None:
            from .evaluators import load_tabfm_pytorch
            native = load_tabfm_pytorch(architecture, None, model.get("device", "cuda"), True)
        else:
            with torch.device("meta"):
                native = architecture.TabFM(**tabfm_classification_config(architecture))
            native.load_state_dict(load_file(model["checkpoint_path"], device="cpu"), strict=True, assign=True)
        if dtype == torch.bfloat16:
            sensitive = {name: tensor.detach().clone() for name, tensor in native.state_dict().items()
                         if "fourier_frequencies" in name or name.endswith("per_dim_scale")
                         or name.startswith("icl_predictor.decoder.")
                         or (name.endswith(".weight") and any(
                             name == module_name + ".weight" and module.__class__.__name__ == "RMSNorm"
                             for module_name, module in native.named_modules()))}
        native.to(device=model.get("device", "cuda"), dtype=dtype).eval()
        if dtype == torch.bfloat16:
            preserve_fp32_tabfm_numerics(native, sensitive)
        _NATIVE_MODELS[key]=native
    if native_model is not None and next(native.parameters()).dtype != dtype:
        raise ValueError("Supplied native TabFM model has mismatched precision")
    cls = cached_classifier_class(TabFMClassifier) if cache_context else TabFMClassifier
    classifier=cls(model=native, n_estimators=model.get("n_estimators", 8), random_state=model.get("random_state", 0), batch_size=ensemble_batch_size)
    classifier.precision=precision
    classifier._stream_test=stream_test
    classifier.internal_prediction_batch_size=prediction_batch_size
    return classifier


def preserve_fp32_tabfm_numerics(model, sensitive):
    """BF16 large tensors with FP32 input/Fourier coefficients and RMSNorm/scales.

    Native pinned forward is reproduced only to avoid rounding numeric inputs
    before Fourier encoding. Fourier projections/attention/residuals remain BF16.
    """
    from types import MethodType
    with torch.no_grad():
        state = model.state_dict()
        for name, value in sensitive.items():
            destination = state[name]
            # Replace the corresponding parameter/buffer, rather than copying
            # FP32 values into BF16 storage and losing precision again.
            parent_name, field = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            restored = value.to(device=destination.device, dtype=torch.float32)
            if field in parent._parameters:
                parent._parameters[field] = torch.nn.Parameter(restored, requires_grad=False)
            else:
                parent._buffers[field] = restored
    def cell(module, x, cat_mask, d=None):
        g = module._group(x, d=d).unsqueeze(-1).float()
        ff, ffc = module.fourier_frequencies.float(), module.fourier_frequencies_cat.float()
        dtype = module.in_linear.weight.dtype
        num_out = module.in_linear(torch.cat([(g*ff).sin(), (g*ff).cos()], dim=-1).to(dtype))
        if cat_mask is not None:
            cat_out = module.in_linear_cat(torch.cat([(g*ffc).sin(), (g*ffc).cos()], dim=-1).to(dtype))
            cmg = module._group(cat_mask[:,None,:].float(), d=d).bool()[...,None]
            return torch.where(cmg, cat_out, num_out).sum(-2)
        return num_out.sum(-2)
    def forward(module, x, y, train_size, cat_mask=None, d=None):
        x = torch.nan_to_num(x, nan=-100.0).float()
        emb = module.cell_embedder(x,y,train_size,cat_mask,d=d)
        emb = module.col_embedder(emb,train_size)
        b,t,_,e = emb.shape
        cls = module.cls_tokens.expand(b,t,-1,-1)
        emb = module.row_interactor(torch.cat([cls,emb],dim=2),d=d)
        emb = module.col_embedder_2(emb,train_size)
        reps = module.row_interactor_2(emb,d=d)
        return module.icl_predictor(reps,y,train_size)
    model.cell_embedder._cell = MethodType(cell, model.cell_embedder)
    model.forward = MethodType(forward, model)
    model._fp32_fourier_inputs = True
    if hasattr(model, "icl_predictor"):
        model.icl_predictor.ln.register_forward_pre_hook(lambda module, args: (args[0].float(),))
        model.icl_predictor.decoder.register_forward_pre_hook(lambda module, args: (args[0].float(),))
    device = next(model.parameters()).device
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
        for module in model.modules():
            if module.__class__.__name__ == "MultiheadAttention":
                module.forward = MethodType(v100_attention_forward, module)
        model._fp32_v100_attention = True


def memory_safe_sdpa(q, k, v, attn_mask=None, scale=1.0):
    """Volta has efficient FP32 SDPA but only quadratic math fallback for BF16."""
    if q.dtype == torch.bfloat16 and q.device.type == "cuda" and torch.cuda.get_device_capability(q.device)[0] < 8:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            output = F.scaled_dot_product_attention(q.float(), k.float(), v.float(),
                                                    attn_mask=attn_mask, scale=scale)
        return output.to(q.dtype)
    return F.scaled_dot_product_attention(q,k,v,attn_mask=attn_mask,scale=scale)


def v100_attention_forward(module, query, key, value, attn_mask=None, rope=None):
    """Pinned native attention projections/scales, using safe FP32 SDPA on V100."""
    from tabfm.src.pytorch.model import rope_interleaved
    b,tq,d = query.shape
    q = module.q_proj(query).view(b,tq,module.nhead,module.hd)
    k = module.k_proj(key).view(b,key.shape[1],module.nhead,module.hd)
    v = module.v_proj(value).view(b,value.shape[1],module.nhead,module.hd)
    if module.rope_base is not None:
        if rope is not None:
            q,k = rope.rotate(q),rope.rotate(k)
        else:
            q,k = rope_interleaved(q,module.rope_base),rope_interleaved(k,module.rope_base)
    q,k = module.query_ln(q),module.key_ln(k)
    scale = 1.442695041 / math.sqrt(module.hd) * F.softplus(module.per_dim_scale.float())
    q = q * scale.to(q.dtype)
    q,k,v = (z.transpose(1,2) for z in (q,k,v))
    out = memory_safe_sdpa(q,k,v,attn_mask=attn_mask,scale=1.0)
    return module.out_proj(out.transpose(1,2).reshape(b,tq,d))


def col_prefill_dense(module, x):
    b, t, h, e = x.shape
    src = x.permute(0, 2, 1, 3).reshape(b*h, t, e)
    hidden_list = []
    for block in module.tf_col.blocks:
        ind = block.ind_vectors.unsqueeze(0).expand(src.shape[0], -1, -1)
        hidden = block.mab1(ind, src, src)
        hidden_list.append(hidden)
        src = block.mab2(src, hidden, hidden)
    out = module.ln_w(module.out_w(src))
    return out.reshape(b, h, t, e).permute(0, 2, 1, 3), hidden_list


def col_prefill(module,x):
    cc=module.col_chunk_size
    if cc is None or x.shape[0]*x.shape[2]<=cc:
        return col_prefill_dense(module,x)
    b,t,h,e=x.shape
    src=x.permute(0,2,1,3).reshape(b*h,t,e)
    outputs=[]; hidden_by_chunk=[]
    for start in range(0,len(src),cc):
        out,hidden=col_prefill_dense(module,src[start:start+cc,:,None,:])
        outputs.append(out[:,:,0]); hidden_by_chunk.append(hidden)
    hidden=[torch.cat([part[i] for part in hidden_by_chunk],dim=0)
            for i in range(len(module.tf_col.blocks))]
    out=torch.cat(outputs,dim=0).reshape(b,h,t,e).permute(0,2,1,3)
    return out,hidden


def col_decode(module, x, hidden_list):
    b, t, h, e = x.shape
    src = x.permute(0, 2, 1, 3).reshape(b*h, t, e)
    cc=module.col_chunk_size
    for block, hidden in zip(module.tf_col.blocks, hidden_list):
        if cc is None or len(src)<=cc:
            src = block.mab2(src, hidden, hidden)
        else:
            src=torch.cat([block.mab2(src[s:s+cc],hidden[s:s+cc],hidden[s:s+cc])
                           for s in range(0,len(src),cc)],dim=0)
    out = module.ln_w(module.out_w(src))
    return out.reshape(b, h, t, e).permute(0, 2, 1, 3)


def projected_kv(attn, normalized):
    b, t, _ = normalized.shape
    k = attn.key_ln(attn.k_proj(normalized).view(b,t,attn.nhead,attn.hd)).transpose(1,2)
    v = attn.v_proj(normalized).view(b,t,attn.nhead,attn.hd).transpose(1,2)
    return k, v


def icl_prefill(module, reps, y):
    r = reps + module.y_encoder(y)
    kv = []
    for block in module.tf_icl.blocks:
        if block.attn.rope_base is not None:
            raise ValueError("Cached ICL adapter requires the pinned no-RoPE architecture")
        kv.append(projected_kv(block.attn, block.pre_attn_ln(r)))
        r = block(r)
    return kv


def icl_decode(module, reps, kv):
    r = reps
    for block, (k, v) in zip(module.tf_icl.blocks, kv):
        attn = block.attn
        b, t, d = r.shape
        q = attn.query_ln(attn.q_proj(block.pre_attn_ln(r)).view(b,t,attn.nhead,attn.hd))
        scale = 1.442695041 / math.sqrt(attn.hd) * F.softplus(attn.per_dim_scale.float())
        q = (q * scale.to(q.dtype)).transpose(1,2)
        out = memory_safe_sdpa(q,k,v,scale=1.0)
        r = r + block.post_attn_ln(attn.out_proj(out.transpose(1,2).reshape(b,t,d)))
        r = r + block._ff(r)
    return module.decoder(module.ln(r))


def prefill(model, x, y, cat_mask, d):
    x = torch.nan_to_num(x, nan=-100.0).to(torch.float32 if getattr(model, "_fp32_fourier_inputs", False) else model.cls_tokens.dtype)
    ts = torch.full((len(x),), x.shape[1], dtype=torch.long, device=x.device)
    emb = model.cell_embedder(x,y,ts,cat_mask,d=d)
    emb, col1 = col_prefill(model.col_embedder, emb)
    cls = model.cls_tokens.expand(len(x), x.shape[1], -1, -1)
    emb = model.row_interactor(torch.cat((cls,emb),dim=2), d=d)
    emb, col2 = col_prefill(model.col_embedder_2, emb)
    reps = model.row_interactor_2(emb,d=d)
    return col1, col2, icl_prefill(model.icl_predictor, reps,y)


def configure_memory_chunks(model,x):
    """Bound intermediate feature activations without tiny low-dimensional GEMMs."""
    b,t,h=x.shape
    model.cell_embedder.row_chunk_size=max(16,min(1024,32768//max(1,b*h)))
    row_chunk=max(64,min(2048,32768//(h+model.row_interactor.num_cls)))
    model.row_interactor.row_chunk_size=row_chunk
    model.row_interactor_2.row_chunk_size=row_chunk
    col_chunk=max(1,min(512,65536//max(1,t)))
    model.col_embedder.col_chunk_size=col_chunk
    model.col_embedder_2.col_chunk_size=col_chunk
    for block in model.icl_predictor.tf_icl.blocks:
        block.ffn_chunk_size=2048


def decode(model, x, cat_mask, d, cache):
    x = torch.nan_to_num(x, nan=-100.0).to(torch.float32 if getattr(model, "_fp32_fourier_inputs", False) else model.cls_tokens.dtype)
    col1, col2, kv = cache
    ts = torch.zeros(len(x), dtype=torch.long, device=x.device)
    y = torch.zeros(x.shape[:2], dtype=torch.long, device=x.device)
    emb = model.cell_embedder(x,y,ts,cat_mask,d=d)
    emb = col_decode(model.col_embedder,emb,col1)
    cls = model.cls_tokens.expand(len(x),x.shape[1],-1,-1)
    emb = model.row_interactor(torch.cat((cls,emb),dim=2),d=d)
    emb = col_decode(model.col_embedder_2,emb,col2)
    reps = model.row_interactor_2(emb,d=d)
    return icl_decode(model.icl_predictor,reps,kv)


def cached_classifier_class(base):
    class CachedTabFMClassifier(base):
        """Cache train column summaries and per-layer ICL K/V, in the explicitly selected compute dtype."""
        def fit(self, X, y, **kwargs):
            self._context_cache = {}
            return super().fit(X,y,**kwargs)

        def _batch_forward(self, Xs, ys, cat_masks=None, ds=None):
            if getattr(self,"_disable_context_cache",False):
                from types import SimpleNamespace
                configure_memory_chunks(self.model, SimpleNamespace(shape=(min(self.batch_size or len(Xs),len(Xs)),Xs.shape[1],Xs.shape[2])))
                return super()._batch_forward(Xs,ys,cat_masks,ds=ds)
            outputs = []
            device = next(self.model.parameters()).device
            size = self.batch_size or len(Xs)
            train_size = ys.shape[1]
            with torch.no_grad():
                for start in range(0,len(Xs),size):
                    end = min(start+size,len(Xs))
                    y = torch.as_tensor(ys[start:end],device=device)
                    if y.dtype == torch.float64:
                        y = y.float()
                    cm = None if cat_masks is None else torch.as_tensor(cat_masks[start:end],device=device)
                    d = (torch.full((end-start,),Xs.shape[-1],dtype=torch.long,device=device)
                         if ds is None else torch.as_tensor(ds[start:end],device=device))
                    if getattr(self,'_stream_test',False):
                        # Keep only one ensemble group's train cache on the GPU.
                        # Reuse it across every query block before moving on.
                        x=torch.as_tensor(Xs[start:end,:train_size],dtype=torch.float32,device=device)
                        configure_memory_chunks(self.model,x)
                        cache=prefill(self.model,x,y,cm,d)
                        del x
                        parts=[]
                        for offset in range(train_size,Xs.shape[1],self.internal_prediction_batch_size):
                            x=torch.as_tensor(Xs[start:end,offset:offset+self.internal_prediction_batch_size],dtype=torch.float32,device=device)
                            configure_memory_chunks(self.model,x)
                            parts.append(decode(self.model,x,cm,d,cache).float().cpu().numpy())
                            del x
                        outputs.append(np.concatenate(parts,axis=1))
                        del cache
                        continue
                    x = torch.as_tensor(Xs[start:end],dtype=torch.float32,device=device)
                    signature = (start,end,train_size,x.shape[-1])
                    if signature not in self._context_cache:
                        self._context_cache[signature] = prefill(self.model,x[:,:train_size],y,cm,d)
                    logits = decode(self.model,x[:,train_size:],cm,d,self._context_cache[signature])
                    outputs.append(logits.float().cpu().numpy())
            return np.concatenate(outputs,axis=0)
    return CachedTabFMClassifier
