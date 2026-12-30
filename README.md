# minicpmo55-stepaudio2-npu

> **非官方社区移植版本**：基于 `minicpmo-utils==2.0.2` 中的因果 `stepaudio2`（Token2wav）改造的**华为昇腾 NPU (`torch_npu`)** 适配版，用于配合 **vLLM-Omni** 在昇腾 NPU（如 Ascend 910B2 / 950DT）上部署 **MiniCPM-o 5.5** 全双工语音解码（Stage 2 / Code2Wav）。

## 改动说明

相比上游 `minicpmo-utils==2.0.2` 中的 `stepaudio2`：
- 在 `stepaudio2/__init__.py` 中自动引入 `torch_npu`
- 将 `token2wav.py` 及相关子模块中硬编码的 `cuda` 设备、`.cuda()`、`torch.cuda.amp.autocast` / `torch.amp.autocast("cuda", ...)`、`torch.cuda.manual_seed_all` 迁移为 `npu` / `torch.npu`
- 将 `onnxruntime` 的 `CUDAExecutionProvider` 替换为 `CPUExecutionProvider`

## 安装

推荐在已配置好 CANN、`torch_npu`、`vllm`（含 PR #76852）、`vllm-ascend` 和 `vllm-omni`（含 PR #13228）的昇腾容器中执行：

```bash
# 1. 安装基础依赖（避免拉入冲突的 onnxruntime-gpu / transformers）
pip install --no-deps minicpmo-utils==2.0.2
pip install --no-deps --reinstall s3tokenizer==0.3.0
pip install hyperpyyaml diffusers librosa soundfile onnxruntime

# 2. 用本仓库的 NPU 版 stepaudio2 覆盖安装
pip install --no-deps --no-build-isolation --force-reinstall \
  git+https://github.com/wenj-yan/minicpmo55-stepaudio2-npu.git
```

## 单独验证（Token2wav NPU 冒烟测试）

```bash
export MODEL_PATH=/path/to/MiniCPM-o-5_5

python - <<'PY'
import os, torch, torch_npu, soundfile as sf
from stepaudio2 import Token2wav

model_path = os.environ["MODEL_PATH"]
decoder = Token2wav(f"{model_path}/assets/token2wav_causal_vocoder", float16=True, n_timesteps=10)
decoder.set_stream_cache(f"{model_path}/assets/ref_audio_zh.wav")

wav1 = decoder.stream([4218] * 28, last_chunk=False, return_waveform=True)
wav2 = decoder.stream([4218] * 15, last_chunk=True, return_waveform=True)
audio = torch.cat([
    torch.as_tensor(wav1, dtype=torch.float32).flatten().cpu(),
    torch.as_tensor(wav2, dtype=torch.float32).flatten().cpu(),
])
print("Success! output samples:", audio.numel(), "duration(s):", audio.numel() / 24000)
sf.write("/tmp/test_stepaudio2_npu.wav", audio.numpy(), 24000)
PY
```

## 配合 vLLM-Omni 启动

参考 `vllm-project/vllm-omni` 仓库中的昇腾官方配方：
- 2× Ascend 910B2：`recipes/OpenBMB/MiniCPM-o-5_5-910B2.md`
- 1× Ascend 950DT：`recipes/OpenBMB/MiniCPM-o-5_5-950DT.md`

## 上游致谢与协议

本仓库基于以下开源项目修改并遵循 **Apache License 2.0** 协议：
- [OpenBMB/MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o) (`minicpmo-utils==2.0.2`)
- [stepfun-ai/Step-Audio2](https://github.com/stepfun-ai/Step-Audio2)
