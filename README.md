# llm-fp8

It seems fp-8 execution is not supported on GPUs using 3rd Gen Ampere architectures. See Github issue: https://github.com/NVIDIA/TensorRT-Model-Optimizer/issues/70; https://github.com/NVIDIA/TransformerEngine/issues/1159; https://github.com/ArcInstitute/evo2/issues/9; official website on compute capability: https://developer.nvidia.com/cuda-gpus; https://massedcompute.com/faq-answers/?question=How%20does%20the%20RTX%20A6000%20ADAs%20tensor%20core%20architecture%20support%20for%20FP8%20precision%20compare%20to%20the%20RTX%20A6000

I tried on NVIDIA RTX A6000, with NVIDIA-SMI 535.54.03, Driver Version: 535.54.03, CUDA Version: 12.2. The training log reproduces the mistake:
```
(te) yudz@amax:/data3/yudz/llm-fp8$ python train_fp8.py  --dataset_name nvidia/OpenMathInstruct-2 --batch_size 12 --mixed_precision fp8 --max_seq_length 1024 --num_of_samples 100000 --use_te --use_wandb --wandb_run_name fp8 --model_name meta-llama/Llama-3.1-8B --weights_cache_dir ../../../data1/yudz/huggingface/hub/models--meta-llama--Llama-3.1-8B
HF login issue: 'HyperParameters' object has no attribute 'hf_access_token'
Model cached at: ../../../data1/yudz/huggingface/hub/models--meta-llama--Llama-3.1-8B
Supported flash-attn versions are >= 2.1.1, <= 2.8.1. Found flash-attn 2.8.3.
[TELlama] load_state_dict shard='model-00001-of-00004.safetensors' missing=450 unexpected=81
[TELlama] load_state_dict shard='model-00002-of-00004.safetensors' missing=451 unexpected=104
[TELlama] load_state_dict shard='model-00003-of-00004.safetensors' missing=451 unexpected=100
[TELlama] load_state_dict shard='model-00004-of-00004.safetensors' missing=449 unexpected=3
/home/yudz/.conda/envs/te/lib/python3.10/site-packages/accelerate/utils/dataclasses.py:432: FutureWarning: FP8RecipeKwargs is deprecated and will be removed in Accelerate v2.0.0. Please use one of the proper FP8 recipe kwargs classes such as TERecipeKwargs or MSAMPRecipeKwargs instead.
  warnings.warn(
The current device has compute capability of (8, 6) which is insufficient for FP8 mixed precision training (requires a GPU Hopper/Ada Lovelace or higher, compute capability of 8.9 or higher). Will use FP16 instead.
Resolving data files: 100%|█████████████████████████████████████████████████████████████| 32/32 [00:01<00:00, 16.55it/s]
Resolving data files: 100%|█████████████████████████████████████████████████████████| 32/32 [00:00<00:00, 235469.70it/s]
Downloading data: 100%|██████████████████████████████████████████████████████████████| 32/32 [00:00<00:00, 76.78files/s]
data/train_5M-00006-of-00014.parquet: 100%|██████████████████████████████████████████| 222M/222M [01:22<00:00, 2.70MB/s]
data/train_5M-00007-of-00014.parquet: 100%|██████████████████████████████████████████| 223M/223M [01:01<00:00, 3.64MB/s]
data/train_5M-00008-of-00014.parquet: 100%|██████████████████████████████████████████| 222M/222M [01:00<00:00, 3.66MB/s]
data/train_5M-00009-of-00014.parquet: 100%|██████████████████████████████████████████| 222M/222M [01:00<00:00, 3.69MB/s]
data/train_5M-00010-of-00014.parquet: 100%|██████████████████████████████████████████| 222M/222M [01:28<00:00, 2.51MB/s]
data/train_5M-00011-of-00014.parquet: 100%|██████████████████████████████████████████| 222M/222M [01:01<00:00, 3.60MB/s]
data/train_5M-00012-of-00014.parquet: 100%|██████████████████████████████████████████| 222M/222M [01:26<00:00, 2.57MB/s]
data/train_5M-00013-of-00014.parquet: 100%|██████████████████████████████████████████| 222M/222M [01:01<00:00, 3.63MB/s]
Generating train split: 100%|████████████████████████████████████| 13972791/13972791 [00:29<00:00, 471818.65 examples/s]
Generating train_1M split: 100%|███████████████████████████████████| 1000000/1000000 [00:02<00:00, 399595.17 examples/s]
Generating train_2M split: 100%|███████████████████████████████████| 2000000/2000000 [00:05<00:00, 334959.82 examples/s]
Generating train_5M split: 100%|███████████████████████████████████| 5000000/5000000 [00:14<00:00, 348896.27 examples/s]
Loading dataset shards: 100%|██████████████████████████████████████████████████████████| 32/32 [00:00<00:00, 358.13it/s]
tokenizer_config.json: 100%|████████████████████████████████████████████████████████| 50.5k/50.5k [00:00<00:00, 759kB/s]
tokenizer.json: 100%|██████████████████████████████████████████████████████████████| 9.09M/9.09M [00:02<00:00, 3.75MB/s]
special_tokens_map.json: 100%|████████████████████████████████████████████████████████| 73.0/73.0 [00:00<00:00, 381kB/s]
Map (num_proc=48): 100%|███████████████████████████████████████████████| 100000/100000 [00:10<00:00, 9577.06 examples/s]
/home/yudz/.conda/envs/te/lib/python3.10/site-packages/accelerate/utils/dataclasses.py:432: FutureWarning: FP8RecipeKwargs is deprecated and will be removed in Accelerate v2.0.0. Please use one of the proper FP8 recipe kwargs classes such as TERecipeKwargs or MSAMPRecipeKwargs instead.
  warnings.warn(
wandb: Currently logged in as: dzyu (dzyu-nanjing-university) to https://api.wandb.ai. Use `wandb login --relogin` to force relogin
wandb: Tracking run with wandb version 0.22.0
wandb: Run data is saved locally in ./runs/wandb/run-20250921_233137-b2v7bdet
wandb: Run `wandb offline` to turn off syncing.
wandb: Syncing run fp8
wandb: ⭐️ View project at https://wandb.ai/dzyu-nanjing-university/llm-fp8
wandb: 🚀 View run at https://wandb.ai/dzyu-nanjing-university/llm-fp8/runs/b2v7bdet
Training:   0%|                                                                             | 0/22500 [00:00<?, ?step/s]Epoch 1/3
Training:   0%|                                                                             | 0/22500 [00:00<?, ?step/s]
Traceback (most recent call last):
  File "/data3/yudz/llm-fp8/train_fp8.py", line 428, in <module>
    finetune_model(
  File "/data3/yudz/llm-fp8/train_fp8.py", line 233, in finetune_model
    outputs = model(**batch)
  File "/home/yudz/.conda/envs/te/lib/python3.10/site-packages/torch/nn/modules/module.py", line 1773, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
  File "/home/yudz/.conda/envs/te/lib/python3.10/site-packages/torch/nn/modules/module.py", line 1784, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/yudz/.conda/envs/te/lib/python3.10/site-packages/accelerate/utils/transformer_engine.py", line 131, in forward
    with fp8_autocast(enabled=enabled, fp8_recipe=fp8_recipe):
  File "/home/yudz/.conda/envs/te/lib/python3.10/contextlib.py", line 135, in __enter__
    return next(self.gen)
  File "/home/yudz/.conda/envs/te/lib/python3.10/site-packages/transformer_engine/pytorch/fp8.py", line 652, in fp8_autocast
    FP8GlobalStateManager.fp8_autocast_enter(
  File "/home/yudz/.conda/envs/te/lib/python3.10/site-packages/transformer_engine/pytorch/fp8.py", line 465, in fp8_autocast_enter
    assert fp8_available, reason_for_no_fp8
AssertionError: Device compute capability 8.9 or higher required for FP8 execution.
Traceback (most recent call last):
  File "/data3/yudz/llm-fp8/train_fp8.py", line 428, in <module>
    finetune_model(
  File "/data3/yudz/llm-fp8/train_fp8.py", line 233, in finetune_model
    outputs = model(**batch)
  File "/home/yudz/.conda/envs/te/lib/python3.10/site-packages/torch/nn/modules/module.py", line 1773, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
  File "/home/yudz/.conda/envs/te/lib/python3.10/site-packages/torch/nn/modules/module.py", line 1784, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/yudz/.conda/envs/te/lib/python3.10/site-packages/accelerate/utils/transformer_engine.py", line 131, in forward
    with fp8_autocast(enabled=enabled, fp8_recipe=fp8_recipe):
  File "/home/yudz/.conda/envs/te/lib/python3.10/contextlib.py", line 135, in __enter__
    return next(self.gen)
  File "/home/yudz/.conda/envs/te/lib/python3.10/site-packages/transformer_engine/pytorch/fp8.py", line 652, in fp8_autocast
    FP8GlobalStateManager.fp8_autocast_enter(
  File "/home/yudz/.conda/envs/te/lib/python3.10/site-packages/transformer_engine/pytorch/fp8.py", line 465, in fp8_autocast_enter
    assert fp8_available, reason_for_no_fp8
AssertionError: Device compute capability 8.9 or higher required for FP8 execution.
wandb:
wandb: 🚀 View run fp8 at:
```

---

## Updates

Another trial on NVIDIA RTX 4090 (8.9 computation capability satisifies the requirements), with NVIDIA-SMI 525.125.06, Driver Version: 525.125.06, CUDA Version: 12.0. According to https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/installation.html?utm_source=chatgpt.com, Transformer Engine requires **NVIDIA Driver supporting CUDA 12.1 or later** as well as **cuDNN 9.3 or later**, which is not met on my machine. I tried to config the environment based on CUDA 12.0 and run previous experiments anyway, but it failed:
```
(fp8) yudz@amax:/data2/yudz/llm-fp8$ python train_fp8.py  --dataset_name ../huggingface/datasets/OpenMathInstruct-2 --batch_size 12 --mixed_precision fp8 --max_seq_length 1024 --num_of_samples 100000 --use_te --use_wandb --wandb_run_name fp8 --model_name meta-llama/Llama-3.1-8B --weights_cache_dir ../huggingface/hub/models--meta-llama--Llama-3.1-8B
HF login issue: 'HyperParameters' object has no attribute 'hf_access_token'
Model cached at: ../huggingface/hub/models--meta-llama--Llama-3.1-8B
Traceback (most recent call last):
  File "/data2/yudz/llm-fp8/train_fp8.py", line 422, in <module>
    model = init_model(hp, use_te=args.use_te)
  File "/data2/yudz/llm-fp8/train_fp8.py", line 160, in init_model
    from te_llama import TELlamaForCausalLM
  File "/data2/yudz/llm-fp8/te_llama.py", line 13, in <module>
    import transformer_engine as te
  File "/data2/yudz/conda/envs/fp8/lib/python3.10/site-packages/transformer_engine/__init__.py", line 11, in <module>
    import transformer_engine.common
  File "/data2/yudz/conda/envs/fp8/lib/python3.10/site-packages/transformer_engine/common/__init__.py", line 308, in <module>
    _TE_LIB_CTYPES = _load_core_library()
  File "/data2/yudz/conda/envs/fp8/lib/python3.10/site-packages/transformer_engine/common/__init__.py", line 300, in _load_core_library
    return ctypes.CDLL(_get_shared_object_file("core"), mode=ctypes.RTLD_GLOBAL)
  File "/data2/yudz/conda/envs/fp8/lib/python3.10/ctypes/__init__.py", line 374, in __init__
    self._handle = _dlopen(self._name, mode)
OSError: libcudnn_graph.so.9: cannot open shared object file: No such file or directory
```
The error is inevitable unless the driver version gets updated, which is physically not possible at the moment. If we do not use transformer engine, we may never get the full hardware-aware FP8 pipeline. Software-simulated FP8 needs our own re-implementation of storage or simulated matmuls in pytorch, which is also impossible. 
