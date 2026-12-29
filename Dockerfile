# Custom RunPod training image for Qwen-Image-2.1 LoRA (ostris/ai-toolkit)
# Reuses RunPod's official PyTorch 2.8 + CUDA 12.8.1 base layer so RunPod nodes
# already cache the heavy base image and only pull our lightweight delta layer!
FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

LABEL org.opencontainers.image.source="https://github.com/MaerdDaedBot/aitoolkit-runpod" \
      org.opencontainers.image.description="Pre-baked ostris/ai-toolkit (Qwen-Image-2.1 ready) + rclone/zstd on RunPod PyTorch 2.8 CUDA 12.8"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    AITK_DIR=/opt/ai-toolkit \
    AITK_VENV=/opt/aitk_venv

# 1. System tools + static rclone (for high-speed parallel Drive sync)
RUN apt-get update && apt-get install -y --no-install-recommends \
      zstd git unzip curl ca-certificates python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rc.zip \
    && unzip -qo /tmp/rc.zip -d /tmp/rc \
    && install -m 755 /tmp/rc/rclone-*/rclone /usr/local/bin/rclone \
    && rm -rf /tmp/rc /tmp/rc.zip

# 2. Clone ostris/ai-toolkit and install verified deps into /opt/aitk_venv
#    while pinning container's native CUDA 12.8 PyTorch 2.8 stack
RUN git clone --depth 1 https://github.com/ostris/ai-toolkit.git "${AITK_DIR}" \
    && python3 -m venv --system-site-packages "${AITK_VENV}" \
    && "${AITK_VENV}/bin/pip" install --no-cache-dir -q --upgrade pip wheel setuptools \
    && "${AITK_VENV}/bin/python" -c "import importlib.metadata as m; \
print('\n'.join(f'{p}=={m.version(p)}' for p in ('torch','torchvision','torchaudio') if p in {d.metadata['Name'].lower() for d in m.distributions()}))" > /tmp/torch_constraints.txt \
    && grep -Ev '^(torch|torchvision|torchaudio|gradio|torchcodec)([=<>!~]|$)' "${AITK_DIR}/requirements_base.txt" > /tmp/aitk_reqs.txt \
    && "${AITK_VENV}/bin/pip" install --no-cache-dir -c /tmp/torch_constraints.txt -r /tmp/aitk_reqs.txt \
    && "${AITK_VENV}/bin/pip" install --no-cache-dir -c /tmp/torch_constraints.txt scipy==1.12.0 hf_transfer \
    && rm -f /tmp/torch_constraints.txt /tmp/aitk_reqs.txt

# 3. Build-time self-check (CPU-only runner friendly: verify all key deps & qwen_image_2 syntax)
RUN "${AITK_VENV}/bin/python" -c "import sys, py_compile, torch, diffusers, transformers, peft, safetensors, accelerate, av, librosa, mutagen, scipy, yaml, omegaconf, hf_transfer; sys.path.insert(0, '${AITK_DIR}'); import toolkit.config_modules; py_compile.compile('${AITK_DIR}/extensions_built_in/diffusion_models/qwen_image_2/qwen_image_2.py', doraise=True); print('BUILD_CHECK_OK torch=' + torch.__version__)"

WORKDIR /workspace
