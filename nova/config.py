"""Public configuration for NOVA-LM.

This module serves as the single source of truth for model hyperparameters,
training settings, file paths, and evaluation prompts.
"""

import os

# Project root directory (the repository root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROJECT_NAME = "NOVA-LM"
MODEL_NAME = "NOVA-500M"

# Model Architecture Specifications (500.00M parameters)
VOCAB_SIZE = 30720
D_MODEL = 1472
N_LAYERS = 18          # NOVA 상태 압축 9층 + Flash-SDPA 9층 (1:1 교차)
ATTN_HEADS = 23        # d_attn = 64
SCATTER_DIM = 928      # 잠재 상태 압축 산란 폭 (초고속·저메모리)
SCATTER_HEADS = 29     # d_scatter = 32
ATTN_EVERY = 2
FFN_HIDDEN = 3758
CAVITY_BOUNCES = 3     # 3-Bounce 다중 홉 공진 공동
SEQ_LEN = 1024         # max_len = 1024

# Training Hyperparameters (Effective batch size = 4, micro-batch = 1 for VRAM efficiency)
BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 4
LR = 3.0e-4
LEARNING_RATE = LR     # Backward compatibility alias
DEFAULT_STEPS = 20000
MAX_SAMPLES = None

# Tokenizer training intentionally uses a bounded, representative corpus.
# Training a 30k BPE vocabulary over every raw document can take longer than
# a short model run without improving the vocabulary proportionally.
TOKENIZER_MAX_TEXTS = 50000
TOKENIZER_MAX_CHARS = 4096

# Default system prompt for SFT and inference
DEFAULT_SYS = "너는 NOVA-LM, 사용자의 말을 정확히 기억하고 논리적으로 답하는 한국어 AI야."

# Checkpoint and artifact paths
CKPT_PATH = os.path.join(PROJECT_ROOT, "nova_500m_ckpt.pt")
PRETRAIN_CKPT_PATH = os.path.join(PROJECT_ROOT, "nova_500m_pretrain.pt")
SFT_CKPT_PATH = os.path.join(PROJECT_ROOT, "nova_500m_sft.pt")
TOK_PATH = os.path.join(PROJECT_ROOT, "nova_500m_bpe.json")
TOKENIZER_PATH = TOK_PATH
CACHE_PATH = os.path.join(PROJECT_ROOT, "nova_500m_cache.pt")
PRETRAIN_CACHE_PATH = os.path.join(PROJECT_ROOT, "nova_500m_pretrain_cache.pt")
DATASET_CACHE_DIR = os.path.join(PROJECT_ROOT, "dataset_cache")

# Evaluation / sampling prompts
PRETRAIN_PROMPTS = [
    "인공지능(AI)은 인간의 학습과 추론 능력을 모방하여",
    "대한민국의 수도는 서울특별시이며, 정치·경제·문화의 중심지로서",
    "지구는 태양계의 세 번째 행성이며 생명체가 존재하는 것으로 알려진",
    "세종대왕은 백성들이 글을 쉽게 배우고 쓸 수 있도록 훈민정음을",
    "컴퓨터 과학에서 알고리즘이란 주어진 문제를 해결하기 위한 일련의",
    "태양 에너지는 지구 생태계를 유지하는 가장 근본적인 에너지원으로",
    "한국의 전통 발효 음식인 김치는 채소를 소금에 절여 고춧가루와 마늘 등으로",
    "양자역학은 미시 세계에서 일어나는 물리 현상을 설명하는 물리학의",
]

SFT_PROMPTS = [
    "안녕하세요! 오늘 기분이 어때요?",
    "지구 온난화를 막기 위해 일상에서 실천할 수 있는 방법 3가지를 알려줘.",
    "고양이와 강아지의 성격적 차이점은 무엇인가요?",
    "시간 관리를 효율적으로 할 수 있는 팁을 추천해줘.",
    "조선시대 세종대왕의 가장 대표적인 업적을 쉽게 설명해줘.",
    "스트레스를 받았을 때 건강하게 해소하는 방법을 알려줘.",
    "라면을 맛있고 꼬들꼬들하게 끓이는 비법을 알려줘.",
    "인공지능이 앞으로 사람들의 일상생활에 어떤 변화를 가져올까요?",
]

__all__ = [
    "PROJECT_ROOT",
    "PROJECT_NAME",
    "MODEL_NAME",
    "VOCAB_SIZE",
    "D_MODEL",
    "N_LAYERS",
    "ATTN_HEADS",
    "SCATTER_DIM",
    "SCATTER_HEADS",
    "ATTN_EVERY",
    "FFN_HIDDEN",
    "CAVITY_BOUNCES",
    "SEQ_LEN",
    "BATCH_SIZE",
    "GRAD_ACCUM_STEPS",
    "LR",
    "LEARNING_RATE",
    "DEFAULT_STEPS",
    "MAX_SAMPLES",
    "TOKENIZER_MAX_TEXTS",
    "TOKENIZER_MAX_CHARS",
    "DEFAULT_SYS",
    "CKPT_PATH",
    "PRETRAIN_CKPT_PATH",
    "SFT_CKPT_PATH",
    "TOK_PATH",
    "TOKENIZER_PATH",
    "CACHE_PATH",
    "PRETRAIN_CACHE_PATH",
    "DATASET_CACHE_DIR",
    "PRETRAIN_PROMPTS",
    "SFT_PROMPTS",
]
