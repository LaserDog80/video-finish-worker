# Pinned GPU video finishing worker image (PyTorch 2.7.1 CUDA 12.8 runtime + FFmpeg 9.1 + RAFT-Large weights)
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_ROOT_USER_ACTION=ignore

RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends curl ca-certificates git xz-utils && \
    rm -rf /var/lib/apt/lists/* && \
    curl -fsSL "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-linux64-gpl-9.1.tar.xz" -o /tmp/ffmpeg.tar.xz && \
    tar -xJf /tmp/ffmpeg.tar.xz -C /tmp && \
    install -m 0755 /tmp/ffmpeg-n9.1-latest-linux64-gpl-9.1/bin/ffmpeg /usr/local/bin/ffmpeg && \
    install -m 0755 /tmp/ffmpeg-n9.1-latest-linux64-gpl-9.1/bin/ffprobe /usr/local/bin/ffprobe && \
    rm -rf /tmp/ffmpeg.tar.xz /tmp/ffmpeg-n9.1-latest-linux64-gpl-9.1 && \
    mkdir -p /opt/homebrew/bin && \
    ln -sf /usr/local/bin/ffmpeg /opt/homebrew/bin/ffmpeg && \
    ln -sf /usr/local/bin/ffprobe /opt/homebrew/bin/ffprobe

RUN pip install --no-cache-dir \
    "opencv-python-headless==4.11.0.86" \
    "pillow==11.2.1" \
    "opencolorio==2.6.0"

# Pre-cache torchvision RAFT-Large weights so Repair pods boot with zero model download
RUN python3 -c "from torchvision.models.optical_flow import raft_large, Raft_Large_Weights; raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False)"

WORKDIR /opt/video-finish
COPY finish_clip.py mov_range.py filmic_finish.py roughen_py.py grade_py.py batch_repair.py repairs.py tier2_prep.py pod_worker.py self_test.py /opt/video-finish/

RUN python3 /opt/video-finish/self_test.py

ENTRYPOINT ["/bin/bash", "-c"]
CMD ["sleep infinity"]
