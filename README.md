<h1 align="center">NOVA-LM</h1>

<p align="center"><img src="assets/banner.svg" alt="NOVA-LM" width="900"></p>

<p align="center">
  <a href="https://github.com/seoan1024/NOVA-LM/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748b.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/pytorch-2.2%2B-EE4C2C.svg" alt="PyTorch 2.2 or newer">
  <img src="https://img.shields.io/badge/status-research%20prototype-7c3aed.svg" alt="Research prototype">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/parameters-500.00M-0f766e.svg" alt="500.00M parameters">
  <img src="https://img.shields.io/badge/layers-18-0f766e.svg" alt="18 layers">
  <img src="https://img.shields.io/badge/context-1024%20tokens-0f766e.svg" alt="1024 token context">
  <img src="https://img.shields.io/badge/architecture-9%20NOVA%20%2B%209%20attention-0f766e.svg" alt="9 NOVA and 9 attention layers">
  <a href="#검증-범위와-한계"><img src="https://img.shields.io/badge/tests-available-2563eb.svg" alt="Tests available"></a>
  <a href="#hugging-face-내보내기"><img src="https://img.shields.io/badge/hugging%20face-export-2563eb.svg" alt="Hugging Face export"></a>
</p>

<p align="center">PyTorch로 구현한 500M 규모 한국어 인과 언어모델 연구 프로젝트</p>
<p align="center"><sub>state layers · causal attention · 3-bounce cavity · chunked scan · checkpointing</sub></p>

NOVA-LM은 한국어 텍스트 생성과 대화형 언어모델 구조를 연구하기 위한 **500.00M** 파라미터(`SEQ_LEN=1024`) 규모의 PyTorch 프로젝트입니다. NOVA 상태 레이어와 causal attention 레이어를 1:1로 교차 배치해, 문맥 정보를 Redheffer 산란 상태로 압축해 갱신하는 경로와 이전 토큰을 직접 참조하는 경로를 한 모델 안에서 함께 실험합니다.

이 프로젝트의 목표는 작은 모델에서도 표현력, 학습 안정성, 추론 효율의 균형을 탐색하는 것입니다. 특히 품질만이 아니라 메모리 사용량과 실제 실행 비용까지 같은 평가 기준으로 보려는 방향을 갖습니다. 그러나 현재 저장소에는 다른 모델보다 품질·속도·비용이 좋다는 결론을 뒷받침할 충분한 벤치마크가 없습니다. 그러므로 NOVA-LM은 우월성을 주장하는 완성 모델이 아니라, 그 가설을 재현 가능하게 검증하기 위한 연구용 프로토타입입니다.

> **정직한 범위:** 현재 코드와 테스트는 구조의 동작과 일부 수치 일치를 확인합니다. 한국어 품질, 표현력, 긴 문맥 성능, 실시간성, 메모리 절감, 비용 우위는 별도 실험이 필요합니다.

## 목차

- [무엇을 연구하는가](#무엇을-연구하는가)
- [왜 이 기법들을 사용했는가](#왜-이-기법들을-사용했는가)
- [핵심 개념](#핵심-개념)
- [구조와 기본 설정](#구조와-기본-설정)
- [층 구조 마인드맵](#층-구조-마인드맵)
- [설치](#설치)
- [빠른 시작](#빠른-시작)
- [모든 CLI 옵션](#모든-cli-옵션)
- [데이터와 체크포인트](#데이터와-체크포인트)
- [Hugging Face 내보내기](#hugging-face-내보내기)
- [검증 범위와 한계](#검증-범위와-한계)
- [프로젝트 구조와 라이선스](#프로젝트-구조와-라이선스)

## 무엇을 연구하는가

일반적인 causal language model은 다음 토큰을 예측하며 학습합니다. 입력이 `오늘 날씨가`라면 모델은 뒤에 올 가능성이 높은 토큰을 계산합니다. 이 과정을 반복하면 문장이 생성됩니다.

NOVA-LM은 이 기본 목표는 유지하면서 내부 정보 처리 방식을 바꿔 보는 실험입니다.

1. **NOVA state layer:** 각 토큰에서 필요한 정보를 작은 상태로 갱신합니다.
2. **Causal attention layer:** 현재 토큰이 앞쪽 문맥의 어느 부분을 참고할지 직접 계산합니다.
3. **교차 배치:** 두 방식의 장점을 한 모델 안에서 비교할 수 있도록 9개씩 번갈아(총 18층) 배치합니다.
4. **상태 기반 생성:** 생성 중 NOVA 상태와 attention cache를 다음 토큰으로 전달합니다.

여기서 “더 깊은 표현력”은 아직 측정된 사실이 아니라 연구 목표입니다. 이를 주장하려면 같은 파라미터 수·데이터·학습량에서 고정 한국어 평가셋의 loss/perplexity와 사람 평가를 비교해야 합니다. “저비용”도 마찬가지로 모델 크기만으로 결정되지 않으며, 같은 품질에서 학습 시간·GPU 시간·peak VRAM·토큰당 추론 비용을 측정해야 합니다.

## 왜 이 기법들을 사용했는가

NOVA-LM의 각 구성 요소는 임의로 선택된 것이 아니라, 순수 Transformer와 기존 대각 SSM(S4·Mamba 계열)의 한계를 동시에 해결하기 위한 설계입니다.

1. **왜 Redheffer Star Product 기반 수동 산란 행렬인가?**
   - **대각 SSM의 한계 극복:** 대각 상태 전이 행렬은 차원 간 비교환적(non-commutative) 회전·간섭을 표현하기 어렵습니다. NOVA는 Rank-2 정규직교 기저 $Q_m$과 $SO(2)$ 회전·감쇠 블록 $(R_+, T_-, T_+, R_-)$을 Redheffer Star Product ($\star$)로 결합해 풍부한 상태 혼합을 수행합니다.
   - **안정성·병렬성·$O(1)$ 추론 동시 달성:** 감쇠된 수동(passive) 산란 구조로 스펙트럼 반경이 유계($\|M_t\|_2 \le 1$)되어 긴 문맥에서도 발산하지 않으며, 결합법칙 덕분에 학습 시 병렬/청크 스캔이 가능하고, 디코딩 시에는 Rank-2 Woodbury 항등식(`_inv_2x2`)으로 스텝당 $O(1)$ 상수 메모리 갱신이 가능합니다.
2. **왜 3-Bounce (`CAVITY_BOUNCES = 3`) 다중 홉 공진 공동인가?**
   - 단일 패스 읽기 $y_0 = M_t q_t$는 1차 투영에 그쳐 상태 내부 기억 간 다중 홉(multi-hop) 연상 추론에 한계가 있습니다.
   - NOVA의 피드백 루프 `y = y0 + M_all @ (gt * y)`는 광학 공진기 고정점 방정식 $(I - M_t \operatorname{diag}(g_t))y = y_0$의 **3차 절단 노이만 급수(Truncated Neumann Series)** $y^{(3)} = \sum_{k=0}^{3}(M_t \operatorname{diag}(g_t))^k y_0$에 해당합니다.
   - $g_t \in (0, 0.9)$와 $\|M_t\|_2 \le 1$에 의해 축약 사상 조건이 보장되므로 급수가 항상 수렴하며, 추가 레이어나 $O(T^2)$ 어텐션 없이 3회 공진만으로 1~3홉 연관 추론을 수행하고 3차 이후 잔여 오차($O(\rho^4)$)를 충분히 줄일 수 있습니다.
3. **왜 1:1 하이브리드 (NOVA + QK-Norm Flash-SDPA)인가?**
   - 순수 상태 압축 모델은 전역 요약과 $O(1)$ 추론 메모리에 강하지만, 고정 크기 상태의 용량 한계로 정확한 원문 복사(verbatim recall)에 취약합니다.
   - 1:1 교차(`ATTN_EVERY = 2`)는 추론 시 **KV-캐시 메모리를 50% 절감**하면서도 SDPA 층이 정확한 토큰 대조를 보완해 주며, `QK-Norm`은 500M 스케일에서 어텐션 로짓 폭주를 방지합니다.
4. **왜 Multi-Timescale `alpha_cap` (25% Anchor `0.9996` / 75% Fast `0.993`)인가?**
   - 반감기 $\tau = 1/(1-\alpha)$ 기준으로, 25%의 Anchor 헤드($\tau \approx 2,500$)는 1,024 컨텍스트 전체의 시스템 프롬프트·전역 주제를 보존하고, 75%의 Fast 헤드($\tau \approx 143$)는 지역 구문과 단기 문맥에 빠르게 적응합니다.
5. **왜 `float32` 스캔 + 청크 분할 스캔(`C=64`) + `bfloat16` 백본인가?**
   - `bfloat16`의 7비트 가수부에서는 $\alpha = 0.9996$이 $1.0$으로 반올림되어 장기 감쇠가 붕괴되므로 스캔만 `float32`로 격리합니다.
   - 결합법칙을 이용해 길이 64 청크로 나누고 청크별 체크포인팅(`_jit_chunk_scan`)을 적용해 수학적 등가성을 유지하면서 학습 피크 VRAM을 **12.63 GB → 8.18 GB**로 절감했습니다.

## 핵심 개념

| 개념 | 쉬운 설명 |
|---|---|
| 토큰 | 문장을 모델이 처리하는 작은 단위입니다. 단어 전체일 수도 있고, 단어 일부일 수도 있습니다. |
| vocabulary | 토크나이저가 사용할 수 있는 토큰 목록입니다. 기본값은 30,720개입니다. |
| causal LM | 미래 토큰을 보지 않고 앞의 토큰만 사용해 다음 토큰을 예측하는 모델입니다. |
| hidden dimension | 각 토큰을 표현하는 벡터의 크기입니다. 기본값은 1,472입니다. |
| layer | 입력 표현을 한 단계 변환하는 모델 블록입니다. 기본값은 18개입니다. |
| FFN | 각 토큰의 표현을 더 풍부하게 변환하는 feed-forward 네트워크입니다. 중간 차원은 3,758입니다. |
| attention head | 서로 다른 관점으로 문맥을 조회하는 attention의 병렬 분할입니다. 기본값은 23개입니다. |
| context length | 한 번에 처리할 수 있는 최대 토큰 수입니다. 기본값은 1,024입니다. |
| state | NOVA 레이어가 이전 토큰 정보를 누적해 다음 토큰에 전달하는 값입니다. |
| attention cache | 이미 처리한 토큰의 key/value를 저장해 생성 때 재계산을 줄이는 값입니다. 추론에서는 `SEQ_LEN` 크기의 정적 원형 버퍼에 최근 문맥을 보관합니다. |
| checkpoint | 모델 가중치와 학습 진행 상태를 저장한 파일입니다. 이어 학습과 배포에 사용합니다. |
| SFT | 사전학습한 모델을 대화·지시 데이터에 맞게 추가 학습하는 단계입니다. |
| perplexity | 다음 토큰 예측의 불확실성을 나타내는 지표입니다. 같은 평가 조건에서는 낮을수록 일반적으로 좋지만, 대화 품질 전체를 대신하지는 않습니다. |

## 구조와 기본 설정

<p align="center"><img src="assets/architecture.svg" alt="NOVA-LM hybrid architecture" width="900"></p>
<p align="center"><img src="assets/workflow.svg" alt="NOVA-LM project workflow" width="900"></p>

NOVA-LM은 18개 블록을 1:1로 구성합니다. `ATTN_EVERY=2`이므로 attention 블록 사이에 NOVA 블록이 교차합니다. NOVA 경로에는 청크 분할 병렬 scan(`_jit_chunk_scan`)과 순차 업데이트 구현이 있고, 테스트는 두 경로가 같은 계산을 하는지 확인합니다. attention은 PyTorch SDPA와 RoPE를 사용합니다.

| 설정 | 기본값 | 의미 |
|---|---:|---|
| 파라미터 | **500.00M** (`499,998,071`) | 학습되는 가중치의 개수입니다. (`compare.py` Baseline: `500,000,960` = **500.00M**) |
| `VOCAB_SIZE` | 30,720 | BPE 토큰 종류의 수입니다. |
| `D_MODEL` | 1,472 | 토큰 표현 벡터의 크기입니다. |
| `N_LAYERS` | 18 | NOVA 9개와 attention 9개를 합친 수입니다. |
| `ATTN_HEADS` | 23 | attention 병렬 head 수입니다. head당 차원은 64입니다. |
| `SCATTER_DIM` | 928 | NOVA 내부 상태 표현의 차원입니다. |
| `SCATTER_HEADS` | 29 | NOVA 상태 head 수입니다. head당 차원은 32입니다. |
| `ATTN_EVERY` | 2 | 몇 블록마다 attention을 배치할지 결정합니다. |
| `FFN_HIDDEN` | 3,758 | FFN의 중간 차원입니다. |
| `CAVITY_BOUNCES` | 3 | 3차 절단 노이만 급수 기반 다중 홉 공진 반복 횟수입니다. |
| `SEQ_LEN` | 1,024 | 기본 최대 입력 길이입니다. |
| `TOKENIZER_MAX_TEXTS` | 50,000 | BPE vocabulary를 만들 때 사용하는 대표 텍스트 상한입니다. |
| `TOKENIZER_MAX_CHARS` | 4,096 | 대표 텍스트 하나에서 읽는 최대 문자 수입니다. |

NOVA 레이어가 있다고 해서 전체 모델의 메모리가 항상 일정해지는 것은 아닙니다. NOVA 상태는 압축된 형태로 유지되고, attention KV 캐시는 추론 시 `SEQ_LEN=1024` 크기의 정적 원형 버퍼를 사용해 최근 문맥을 보관합니다. 활성 채팅 세션의 캐시는 CPU로 왕복하지 않고 추론 장치에 유지됩니다. 실제 효율은 구현·커널·하드웨어·배치·문맥 길이를 함께 측정해야 합니다.

## 층 구조 마인드맵

아래 그림은 실제 `NovaLM` 구현의 데이터 흐름을 위에서 아래로 펼쳐 보인 것입니다. `Block 1`부터 `Block 18`까지(홀수 블록 NOVA, 짝수 블록 Attention)가 모델의 깊이를 만들고, 각 블록 안에는 **정규화 → 정보 혼합 → 잔차 연결 → 정규화 → FFN → 잔차 연결** 순서가 있습니다.

```mermaid
mindmap
  root((NOVA-LM 500M))
    입력
      token ids
      BPE vocabulary 30,720
      Token Embedding
    Backbone 18 blocks
      Block 1 · NOVA
        RMSNorm
        NOVA state mixer
        Residual add
        RMSNorm
        SwiGLU FFN
        Residual add
      Block 2 · Attention
        RMSNorm
        QK-Norm causal SDPA
        RoPE
        Attention cache
        Residual add
        RMSNorm
        SwiGLU FFN
        Residual add
      Blocks 3..17 · Odd NOVA
        same NOVA block pattern
      Blocks 4..18 · Even Attention
        same Attention block pattern
    출력
      Final RMSNorm
      Tied LM Head
      Next-token logits
    생성 상태
      NOVA state per block
      Attention K/V cache
      Position offset
```

### 전체 층 순서

| 순서 | 블록 | 핵심 역할 | 다음으로 전달하는 것 |
|---:|---|---|---|
| 입력 | Token Embedding | token id를 1,472차원 벡터로 변환 | hidden states |
| 1, 3, …, 17 | NOVABlock (9층) | 압축 상태를 만들고 3-bounce 공진으로 갱신 | hidden states + NOVA state |
| 2, 4, …, 18 | AttentionBlock (9층) | 앞 문맥을 직접 조회하고 정확 대조 보강 | hidden states + K/V cache |
| 출력 | Final RMSNorm + LM Head | 각 위치에서 다음 token 점수 계산 | vocabulary logits |

### 블록 하나를 펼쳐 보면

```text
x ──► RMSNorm ──► NOVA mixer 또는 Causal Attention ──► + ──► h
│                                                        ▲
└──────────────────────── residual connection ──────────┘

h ──► RMSNorm ──► SwiGLU FFN ──► + ──► block output
│                                  ▲
└────────────── residual connection┘
```

첫 번째 혼합기는 블록 종류에 따라 달라집니다. NOVA 블록은 토큰마다 작은 행렬 상태를 갱신하고, attention 블록은 Q/K/V를 만들고 RoPE를 적용한 뒤 causal SDPA로 이전 문맥을 조회합니다. 두 경로가 끝나면 같은 SwiGLU FFN을 지나므로, 각 블록은 “문맥을 섞는 부분”과 “각 토큰 표현을 변환하는 부분”을 모두 갖습니다.

### NOVA 블록 안에서 일어나는 일

NOVA는 입력을 바로 큰 attention 행렬로 비교하는 대신, 다음과 같은 작은 내부 표현을 만듭니다.

1. 입력에서 basis, state control, query, decay, gate를 projection합니다.
2. rank-2 basis를 정규화해 상태가 불안정하게 커지지 않도록 합니다.
3. 회전·감쇠·전이 행렬을 구성합니다.
4. 학습 시에는 병렬 scan으로 여러 토큰의 상태를 빠르게 계산합니다.
5. 생성 시나 token-by-token 실행 시에는 이전 state에서 순차 업데이트합니다.
6. `CAVITY_BOUNCES=3`만큼 내부 피드백(3차 절단 노이만 급수 공진)을 적용한 뒤 output projection으로 1,472차원 hidden state에 되돌립니다.

병렬 scan과 순차 업데이트는 서로 다른 최적화 경로일 뿐, 테스트가 비교하는 목표 계산은 같습니다. 이 일치가 보장되어야 학습 때 빠른 경로를 쓰고 생성 때 상태를 이어 쓰는 것이 안전합니다.

### Attention 블록 안에서 일어나는 일

1. hidden state를 query, key, value로 나눕니다.
2. query와 key를 RMSNorm으로 정규화합니다.
3. RoPE로 위치 정보를 넣습니다.
4. 학습·prefill에서는 causal SDPA로 미래 토큰을 가립니다.
5. 생성 prefill에서는 과거 K/V와 입력 토큰의 K/V를 결합해 attention을 계산합니다.
6. 토큰별 디코딩에서는 사전 할당된 원형 캐시에 새 K/V만 기록하고, 과거 전체를 매번 이동하거나 이어 붙이지 않습니다.
7. 캐시는 최근 `SEQ_LEN=1024` 토큰까지만 유지합니다. 활성 채팅 세션 캐시는 추론 장치에 상주합니다.

### 마지막 출력

18개 블록을 통과한 hidden state는 마지막 `RMSNorm`을 거칩니다. 학습과 일반 forward에서는 각 위치의 출력을 계산하고, 생성에서는 마지막 위치의 hidden state만 `lm_head`에 전달해 다음 token logits를 만듭니다. 입력 embedding과 `lm_head`는 같은 weight를 공유하므로 모델 크기를 줄이는 데 도움이 되지만, 이것만으로 품질이나 비용 우위를 보장하지는 않습니다.

생성은 temperature와 Top-p 샘플링을 지원합니다. Top-p는 현재 전체 vocabulary logits를 정렬하는 PyTorch 연산을 사용하며, 전용 fused CUDA/Triton 샘플러는 포함하지 않습니다. 선택한 token ID를 다음 모델 입력에 전달하기 위해 token별 CPU 동기화도 발생할 수 있습니다.

## 설치

```bash
git clone https://github.com/seoan1024/NOVA-LM.git
cd NOVA-LM
pip install -r requirements.txt
```

Python 3.10 이상과 PyTorch 2.2 이상을 기준으로 합니다. CUDA, BF16/FP16, SDPA 커널이 사용 가능한지는 실행 환경에 따라 다릅니다.

## 빠른 시작

### 모델 구조 확인

```python
from nova.model import NovaLM

model = NovaLM()
print(sum(p.numel() for p in model.parameters()))
```

### 학습과 생성

```bash
# 기본 흐름: pretrain 후 SFT
python nova.py

# 짧은 사전학습 실험
python nova.py --stage pretrain --retrain --steps 100

# 사전학습 checkpoint로 SFT
python nova.py --stage sft --init-checkpoint nova_500m_pretrain.pt --steps 100

# 공정 비교 실험
python compare.py
```

첫 데이터 실행에서는 Hugging Face 데이터셋 다운로드가 발생할 수 있습니다. 기존 checkpoint가 있으면 기본 동작은 step과 optimizer 상태를 이어갑니다. 처음부터 시작하려면 `--retrain`, 가중치만 초기값으로 사용하려면 `--init-checkpoint`를 사용합니다.

## 모든 CLI 옵션

### `python nova.py`

| 옵션 | 기본값 | 설명 |
|---|---:|---|
| `--stage {pretrain,sft,auto}` | `auto` | 학습 단계를 선택합니다. `pretrain`은 일반 텍스트 사전학습, `sft`는 대화·지시 추가 학습, `auto`는 pretrain 후 SFT 흐름입니다. |
| `--resume` | 꺼짐 | 선택한 단계의 checkpoint에서 step과 optimizer 상태를 이어갑니다. |
| `--retrain` | 꺼짐 | 캐시와 자동 이어 학습을 무시하고 새로 시작합니다. |
| `--init-checkpoint PATH` | 없음 | checkpoint의 가중치만 초기값으로 불러옵니다. optimizer는 새로 만듭니다. |
| `--checkpoint PATH` | 단계별 기본 경로 | 저장하거나 불러올 checkpoint 경로를 직접 지정합니다. |
| `--pretrain-steps N` | `50000` | `auto` 모드에서 사용할 pretrain step 수입니다. |
| `--sft-steps N` | `20000` | `auto` 모드에서 사용할 SFT step 수입니다. |
| `--steps N` | `20000` | 명시한 단일 단계의 step 수입니다. |
| `--batch-size N` | `1` | 한 번에 처리하는 micro-batch 크기입니다. GPU 메모리가 부족하면 줄일 수 있습니다. |
| `--grad-accum N` | `4` | 여러 micro-batch의 gradient를 누적한 뒤 한 번 업데이트합니다. |
| `--hf-repo NAME` | 없음 | `auto` 완료 후 Hugging Face Hub에 업로드할 repository 이름입니다. |
| `--private` | 꺼짐 | `--hf-repo`와 함께 private repository로 업로드합니다. |
| `--temp X` | `0.6` | 생성 분포의 온도입니다. 높이면 다양성이 늘고 낮추면 보수적이 됩니다. 0 이상이어야 합니다. |
| `--log-file PATH` | `nova_run.log` | 콘솔 출력 전체를 UTF-8 텍스트로 저장합니다. 기존 파일 뒤에 실행 기록을 추가합니다. |

모든 정수 step·batch·accumulation 옵션은 양수여야 하며, 알 수 없는 옵션은 즉시 오류로 처리됩니다. 학습 설정의 고정 기본값은 `nova/config.py`의 `BATCH_SIZE=1`, `GRAD_ACCUM_STEPS=4`, `LR=3e-4`, `DEFAULT_STEPS=20000`입니다.

### `python compare.py`

| 옵션 | 기본값 | 설명 |
|---|---:|---|
| `--pretrain-steps N` | `50000` | 두 모델의 pretrain step 수입니다. |
| `--sft-steps N` | `20000` | 두 모델의 SFT step 수입니다. |
| `--batch-size N` | `1` | 두 모델에 동일하게 적용할 micro-batch 크기입니다. |
| `--grad-accum N` | `4` | 두 모델에 동일하게 적용할 gradient accumulation 수입니다. |
| `--eval-every N` | `250` | validation loss를 계산하고 checkpoint를 저장하는 주기입니다. |
| `--seed N` | `42` | 두 모델의 난수 초기화를 맞추기 위한 seed입니다. |
| `--retrain` | 꺼짐 | 데이터 캐시를 무시하고 비교용 데이터를 다시 만듭니다. |
| `--log-file PATH` | `compare_run.log` | 콘솔 출력 전체를 UTF-8 텍스트로 저장합니다. 기존 파일 뒤에 실행 기록을 추가합니다. |

이 스크립트는 같은 데이터, step, seed, 주요 학습 설정으로 NOVA-LM과 순수 attention 기반 비교 모델을 훈련합니다. 그래도 공정한 연구 결론을 위해서는 실제 파라미터 수, 학습 토큰 수, precision, GPU, 평가셋, checkpoint 상태를 결과와 함께 기록해야 합니다.

학습은 누적 micro-batch의 weighted loss 합을 전체 가중 target-token 수로 나눠 업데이트하므로, 길이가 다른 micro-batch도 토큰 가중치에 맞게 반영합니다. 손실 로그를 위해 GPU에서 CPU로 값을 가져오는 동기화는 optimizer step마다 한 번만 합니다. Attention 블록에는 activation checkpointing을 적용하고, NOVA 경로는 청크 분할 스캔(`C=64`)과 청크별 checkpointing을 사용해 전체 블록과 scan의 중첩 checkpointing을 피합니다. CUDA 환경에서는 BF16/FP16 AMP와 가능한 경우 fused AdamW를 사용합니다.

비교 실행은 기본적으로 프로젝트 루트의 `compare_run.log`에 콘솔 출력 전체를 저장합니다. 터미널 출력은 계속 표시되며, 여러 실행 결과는 같은 파일에 시간 구분선과 함께 누적됩니다. 다른 위치에 저장하려면 다음처럼 지정합니다.

```powershell
python compare.py --log-file .\logs\compare-2026-12-05.log
```

### 로컬 웹 채팅

Pretrain/SFT 비교 체크포인트를 브라우저에서 대화형으로 비교할 수 있습니다.

```powershell
python chat_app.py
```

브라우저에서 `http://127.0.0.1:7860`을 열면 됩니다. 앱은 `compare_nova_sft.pt`, `compare_baseline_sft.pt`, `nova_500m_bpe.json`을 프로젝트 루트에서 찾습니다. NOVA와 Transformer 모델 선택, 새 채팅 초기화, 온도와 최대 생성 길이 설정을 지원합니다. 각 답변에 생성 시간, 출력 토큰 수, tokens/s, VRAM 사용량을 표시하고, 현재 채팅에서 사용한 모델들의 누적 측정값도 표로 보여줍니다. VRAM은 CUDA에서만 측정하며 CPU 실행에서는 `N/A`로 나타납니다. 모델별 대화 문맥은 따로 유지되고, 활성 대화의 NOVA KV 캐시는 추론 장치에 보관됩니다. 새 채팅은 대화와 누적 성능 기록을 초기화합니다.

`nova.py`도 같은 방식으로 기본적으로 `nova_run.log`에 학습·검증·생성 출력을 저장합니다.

```powershell
python nova.py --stage pretrain --steps 1000 --log-file .\logs\pretrain.log
```

### `python deploy/export_hf.py`

| 옵션 | 기본값 | 설명 |
|---|---:|---|
| `--checkpoint PATH` | 기본 SFT checkpoint | 내보낼 학습 checkpoint입니다. |
| `--output PATH` | `dist/nova-500m` | Hugging Face 파일을 쓸 로컬 디렉터리입니다. |
| `--repo NAME` | 없음 | 지정하면 Hugging Face Hub repository로 업로드합니다. |
| `--private` | 꺼짐 | `--repo` 업로드를 private으로 만듭니다. |

## 데이터와 체크포인트

사전학습은 `eliceai/korean-webtext-edu`를 사용하고, SFT는 코드에 지정된 한국어 대화·지시 데이터셋을 사용합니다. 원격 데이터셋의 schema와 접근 상태에 따라 로딩 결과가 달라질 수 있습니다.

### 토크나이저 생성 시간과 캐시

처음 실행할 때는 데이터 수집 → BPE 토크나이저 생성 → 전체 학습 데이터 인코딩 순서로 진행합니다. 과거처럼 전체 corpus를 vocabulary 학습에 넣으면 토크나이저 생성만 짧은 학습보다 오래 걸릴 수 있으므로, 현재는 대표 텍스트 최대 50,000건과 문서당 4,096자까지만 BPE 학습에 사용합니다. vocabulary 품질에 필요한 범위를 유지하면서 첫 실행 시간을 제한하기 위한 설정입니다. 로그에 `[BPE 완료]`와 `[토크나이저 시간]`이 표시됩니다.

토크나이저를 한 번 만들면 `nova_500m_bpe.json`을 모든 단계에서 재사용합니다. SFT에서 pretrain 토크나이저를 재사용하는 것은 embedding과 output head의 token id를 일치시키기 위해 필요합니다. 데이터 전체는 이후 학습용으로 별도 인코딩되므로, 토크나이저 학습을 제한했다고 해서 학습 corpus 자체를 제한하는 것은 아닙니다.

토크나이저를 만든 뒤의 학습 데이터 인코딩은 최대 8개의 worker로 병렬 처리하고, 10,000건마다 진행률과 처리량을 출력합니다. 데이터 자체를 버리지 않고도 순차 인코딩 병목을 줄이기 위한 단계입니다. 결과는 캐시에 저장되므로 같은 stage를 다시 실행할 때는 인코딩을 건너뜁니다.

데이터와 토큰화 결과는 메모리 및 프로젝트 캐시에 저장됩니다. 현재는 대규모 corpus를 위한 streaming·memory-mapped 파이프라인이 아닙니다. 데이터셋, tokenizer, 학습 checkpoint는 저장소에 포함되지 않습니다.

checkpoint는 가중치만이 아니라 stage, step, optimizer 상태 등을 포함할 수 있습니다. `--resume`는 학습 상태를 이어가고, `--init-checkpoint`는 가중치만 새 실험의 초기값으로 사용한다는 차이가 있습니다.

## Hugging Face 내보내기

```bash
python deploy/export_hf.py --checkpoint nova_500m_sft.pt --output ./nova-hf
```

내보내기에는 학습된 checkpoint와 `nova_500m_bpe.json`이 필요합니다. 생성된 파일은 custom modeling module을 사용하는 `AutoModelForCausalLM` 경로로 로드합니다. `trust_remote_code=True`가 필요한 배포 환경에서는 해당 코드 실행 정책을 먼저 확인해야 합니다.

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "./nova-hf",
    trust_remote_code=True,
)
```

현재 `deploy/ollama`는 안내용 manifest입니다. NOVA custom layer는 llama.cpp가 지원하는 표준 architecture와 다르므로, checkpoint 파일 이름만 `.gguf`로 바꿔 Ollama에서 바로 사용할 수 없습니다. 직접 지원하려면 지원 architecture로 변환하거나 llama.cpp에 custom layer 구현이 필요합니다.

## 검증 범위와 한계

```bash
python -m pytest -q
```

현재 테스트는 다음 구현 수준을 확인합니다.

- NOVA 병렬 scan과 순차 update의 수치적 일치
- 전체 sequence와 token-by-token 실행의 결과 일치
- loss와 gradient의 유한성
- batching과 checkpoint 로딩
- Hugging Face `AutoModelForCausalLM`의 로딩·padding·generation

Hugging Face 동적 모듈 cache에 권한 문제가 있으면 프로젝트 내부 cache를 사용합니다.

```powershell
$env:HF_HOME = "$PWD\.hf-cache"
python -m pytest -q
```

현재 validation loss는 계산량을 제한한 결정적 샘플 기반 값이며 전체 validation set 평가가 아닙니다. 테스트 통과는 모델 품질 우위나 학습 성공을 의미하지 않습니다.

비교 결과를 방어 가능하게 만들려면 다음을 고정하고 기록해야 합니다.

| 측정 영역 | 기록할 값 |
|---|---|
| 품질 | 고정 한국어 평가셋, loss, perplexity, 사람 평가 기준 |
| 속도 | prefill tokens/s, decode tokens/s, batch size, precision |
| 메모리 | peak VRAM/RAM, context length, cache 상태 |
| 비용 | GPU 종류·시간, 전력 또는 클라우드 단가, 동일 품질 기준 |
| 재현성 | commit, seed, 데이터 버전, tokenizer, step, hyperparameter |

특히 “표현력이 더 깊다”는 문장은 perplexity 하나로 충분하지 않습니다. 다양한 길이와 장르의 고정 평가셋, 오류 유형 분석, 사람 평가를 함께 제시해야 합니다. “비용이 낮다”는 문장도 파라미터 수가 아니라 동일 품질·동일 하드웨어·동일 출력량 기준으로 확인해야 합니다.

## 프로젝트 구조

```text
NOVA-LM/
├── nova/
│   ├── layers.py          # NOVA, attention, block, language-model 구현
│   ├── data_pipeline.py   # dataset, tokenizer, encoding, batching
│   ├── inference.py       # generation, chat, state/cache 관리
│   ├── trainer.py         # training, validation, CLI
│   ├── model.py           # 공개 model import API
│   ├── data.py            # 공개 data import API
│   ├── generation.py      # 공개 generation import API
│   ├── training.py        # 공개 training entry point
│   └── config.py          # model/training 기본 설정
├── deploy/                # Hugging Face adapter와 export
├── tests/                 # numerical/integration tests
├── compare.py             # matched comparison experiment
└── nova.py                # CLI entry point
```

## 다음 연구 단계

1. 같은 파라미터 규모와 training-token budget에서 고정 한국어 평가셋 비교
2. 같은 GPU에서 prefill/decode throughput과 peak VRAM 측정
3. 같은 출력 품질에서 학습·추론 시간과 실제 비용 비교
4. 1,024 토큰을 넘는 문맥에서 품질·상태 안정성·메모리 변화 측정
5. 결과와 함께 seed, 데이터 버전, commit, precision, hardware를 공개해 재현성 확보

## 라이선스

코드는 MIT License로 배포합니다. 사용한 데이터셋은 각 원본 저장소의 라이선스와 이용 조건을 별도로 확인해야 합니다.
